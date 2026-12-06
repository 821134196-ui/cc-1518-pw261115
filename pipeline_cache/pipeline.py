"""两任务本地流水线：共享冻结前端 + 版本化激活缓存调度。

调度方式
========
每个训练步按 *阶段* 交替推进任务 A/B（A 的 stage s、B 的 stage s、
再进入 stage s+1），因此一条任务持有的借用租约在另一条任务计算期间
始终未释放 —— 可以直接验证“仍在借用的旧版本条目禁止淘汰”。

解冻与版本
==========
* 任务 A 在 unfreeze_after 之后解冻前端：反向收集前端梯度，优化器
  步进后向 ParamStore 提交不可变新版本，A 的前端版本指针前移；
* 任务 B 始终冻结，继续按旧版本摘要构造版本键、复用旧条目；
* head 为各任务私有，每步独立更新。

每一步都记录：版本键、命中/未命中/重算事件、激活摘要、参数版本、
租约编号，供与 eternal 基准逐步骤核对。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .cache import ActivationCache, Lease
from .keys import VersionKey
from .model import (
    ParamStore,
    config_digest,
    head_backward,
    head_forward,
    init_frontend,
    init_head,
    make_batch,
    make_target,
    sgd_update,
    stage_backgrad,
    stage_forward,
    stage_param_grads,
)
from .tensor import fingerprint, weights_fingerprint

N_STAGES = 3


@dataclass
class Task:
    name: str
    worker_id: int
    head: list                      # [W, b] 私有
    unfreeze_after: int             # 该步之后解冻（-1 表示全程冻结）
    frontend_version: int = 0       # 当前使用的前端参数版本指针
    # 运行期暂存
    prev_act: object = None
    prev_digest: str = ""
    open_lease: Lease | None = None
    local_caches: list = field(default_factory=list)
    stage_acts: list = field(default_factory=list)


@dataclass
class StageEvent:
    task: str
    step: int
    stage: int
    event: str                      # hit / miss / recompute
    key: str
    activation_digest: str
    param_version: int
    lease_id: int
    worker_id: int


@dataclass
class RunResult:
    events: list
    activation_table: list          # (task, step, stage, key_short, digest)
    weight_checkpoints: list        # 每步结束后的权重核对点
    final_frontend_digest: str
    final_head_digests: dict
    cache_snapshot: dict
    param_versions_kept: list


class Pipeline:
    def __init__(self, cache: ActivationCache, lr: float = 0.05,
                 cfg_digest: str | None = None):
        self.cache = cache
        self.lr = lr
        self.param_store = ParamStore(init_frontend())
        self.cfg_digest = cfg_digest or config_digest()
        self.events: list[StageEvent] = []
        self.weight_checkpoints = []

    # ------------------------------------------------------------------
    def make_task(self, name: str, worker_id: int, head_seed: int,
                  unfreeze_after: int) -> Task:
        W, b = init_head(head_seed)
        return Task(name=name, worker_id=worker_id, head=[W, b],
                    unfreeze_after=unfreeze_after)

    # ------------------------------------------------------------------
    def _data_for(self, task_name: str, step: int):
        # 两条任务在第 1 步使用完全相同的批次（同 seed），演示输入一致
        # 且前端版本一致时的跨任务复用；其余批次各自不同。
        if step == 1:
            batch_seed, target_seed = 9001, 9002
        else:
            batch_seed = 1000 + step + (0 if task_name == "A" else 500)
            target_seed = 2000 + step + (0 if task_name == "A" else 500)
        return make_batch(batch_seed), make_target(target_seed)

    # ------------------------------------------------------------------
    def _release_open(self, task: Task):
        if task.open_lease is not None:
            self.cache.release(task.open_lease)
            task.open_lease = None

    def _process_stage(self, task: Task, step: int, stage: int):
        pv = self.param_store.get(task.frontend_version)
        W, b = pv.params[stage]

        if stage == 0:
            x = task.prev_act
            input_digest = task.prev_digest
        else:
            x = task.prev_act
            input_digest = task.prev_digest

        key = VersionKey(
            stage=stage,
            input_digest=input_digest,
            param_digest=self.param_store.stage_digest(task.frontend_version, stage),
            config_digest=self.cfg_digest,
        )

        payload, lease = self.cache.acquire(key, task.worker_id)
        if payload is None:
            # 未命中（或丢失后重算）：本地执行前向
            y, local = stage_forward(x, W, b)
            before = self.cache.n_recomputes
            payload = self.cache.commit(
                lease, y,
                input_digest,
                self.param_store.stage_digest(task.frontend_version, stage),
                self.cfg_digest,
            )
            event = "recompute" if self.cache.n_recomputes > before else "miss"
        else:
            event = "hit"
            # 命中时没有保存局部 (x, z)，用任务本地保留的上游激活重建，
            # 供反向传播使用（确定性重算，不触碰共享缓存的借用语义）。
            z = x @ W + b
            local = (x, z)

        ev = StageEvent(
            task=task.name, step=step, stage=stage, event=event,
            key=key.short(), activation_digest=fingerprint(payload),
            param_version=task.frontend_version, lease_id=lease.lease_id,
            worker_id=task.worker_id,
        )
        self.events.append(ev)

        # 上一级的借用到此才被消费完，释放；当前级借用保持开放
        self._release_open(task)
        task.open_lease = lease
        task.local_caches.append(local)
        task.stage_acts.append(payload)
        task.prev_act = payload
        task.prev_digest = ev.activation_digest

    # ------------------------------------------------------------------
    def _run_step(self, tasks: list[Task], step: int):
        for t in tasks:
            batch, target = self._data_for(t.name, step)
            t.prev_act = batch
            t.prev_digest = fingerprint(batch)
            t.local_caches = []
            t.stage_acts = []

        # 阶段级交替：A.s, B.s, A.s+1, B.s+1 ...
        for stage in range(N_STAGES):
            for t in tasks:
                self._process_stage(t, step, stage)

        # head 前向 + 损失反向（head 为任务私有，不进共享缓存）
        step_grads: dict[str, list] = {}
        trainable_frontend: dict[str, bool] = {}
        for t in tasks:
            self._release_open(t)  # 最后一级激活已交给 head
            W_h, b_h = t.head
            pred, head_x = head_forward(t.stage_acts[-1], W_h, b_h)
            _, target = self._data_for(t.name, step)
            grad, gW_h, gb_h = head_backward(pred, target, head_x, W_h)

            trainable = t.unfreeze_after >= 0 and step > t.unfreeze_after
            trainable_frontend[t.name] = trainable
            frontend_grads = []
            for s in range(N_STAGES - 1, -1, -1):
                pv = self.param_store.get(t.frontend_version)
                W_s, _ = pv.params[s]
                if trainable:
                    gW, gb = stage_param_grads(grad, t.local_caches[s])
                    frontend_grads.append((gW, gb))
                grad = stage_backgrad(grad, t.local_caches[s], W_s)
            frontend_grads.reverse()
            step_grads[t.name] = (frontend_grads, gW_h, gb_h)

        # 优化器步进：先推进解冻任务的前端参数版本，再更新各自 head
        for t in tasks:
            frontend_grads, gW_h, gb_h = step_grads[t.name]
            if trainable_frontend[t.name]:
                pv = self.param_store.get(t.frontend_version)
                new_params = [(W.copy(), b.copy()) for W, b in pv.params]
                sgd_update(new_params, frontend_grads, self.lr)
                new_ver = self.param_store.append_version(new_params)
                t.frontend_version = new_ver
            sgd_update([tuple(t.head)], [(gW_h, gb_h)], self.lr)

        # 权重核对点：A/B 各自看到的前端版本 + 两个 head
        checkpoint = {"step": step, "tasks": {}}
        for t in tasks:
            pv = self.param_store.get(t.frontend_version)
            checkpoint["tasks"][t.name] = {
                "frontend_version": t.frontend_version,
                "frontend_digest": pv.digest[:12],
                "head_digest": weights_fingerprint(t.head)[:12],
            }
        self.weight_checkpoints.append(checkpoint)

    # ------------------------------------------------------------------
    def run(self, n_steps: int = 4) -> RunResult:
        task_a = self.make_task("A", worker_id=1, head_seed=11,
                                unfreeze_after=1)   # 第 1 步后解冻
        task_b = self.make_task("B", worker_id=2, head_seed=22,
                                unfreeze_after=-1)  # 全程冻结
        tasks = [task_a, task_b]

        for step in range(n_steps):
            self._run_step(tasks, step)

        latest = self.param_store.get(self.param_store.latest)
        table = [
            (e.task, e.step, e.stage, e.key, e.activation_digest[:12],
             e.param_version, e.event)
            for e in self.events
        ]
        return RunResult(
            events=self.events,
            activation_table=table,
            weight_checkpoints=self.weight_checkpoints,
            final_frontend_digest=latest.digest,
            final_head_digests={
                t.name: weights_fingerprint(t.head) for t in tasks
            },
            cache_snapshot=self.cache.snapshot(),
            param_versions_kept=sorted(self.param_store._versions),
        )
