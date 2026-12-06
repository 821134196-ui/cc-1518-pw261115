"""独立基准真相（ground truth）：不经过任何共享缓存，两条任务各自
顺序前向/反向，所有激活逐级重算。它与流水线使用完全相同的确定性
输入、初始化种子和优化规则，因此每个 (任务, 步, 级) 的激活摘要、
每步权重摘要都应当与 ETERNAL 模式逐字节一致。

ETERNAL（跑完不断开）缓存的结果再与本模块互相印证，形成双重参照。
"""

from __future__ import annotations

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
from .pipeline import N_STAGES
from .tensor import fingerprint, weights_fingerprint


def _data_for(task_name: str, step: int):
    if step == 1:
        return make_batch(9001), make_target(9002)
    batch_seed = 1000 + step + (0 if task_name == "A" else 500)
    target_seed = 2000 + step + (0 if task_name == "A" else 500)
    return make_batch(batch_seed), make_target(target_seed)


def run_ground_truth(n_steps: int = 4, lr: float = 0.05) -> dict:
    store = ParamStore(init_frontend())  # 仅用作版本/摘要助手，不参与缓存
    head_a = list(init_head(11))
    head_b = list(init_head(22))
    heads = {"A": head_a, "B": head_b}
    version_ptr = {"A": 0, "B": 0}

    activations = {}          # (task, step, stage) -> digest
    used_versions = {}        # (task, step) -> 前端版本
    checkpoints = []

    for step in range(n_steps):
        per_step_frontend_grads = {}
        head_grads = {}
        for name in ("A", "B"):
            x, target = _data_for(name, step)
            pv = store.get(version_ptr[name])
            used_versions[(name, step)] = version_ptr[name]
            caches, acts = [], []
            for s in range(N_STAGES):
                W, b = pv.params[s]
                y, local = stage_forward(x, W, b)
                activations[(name, step, s)] = fingerprint(y)
                caches.append(local)
                acts.append(y)
                x = y

            W_h, b_h = heads[name]
            pred, head_x = head_forward(acts[-1], W_h, b_h)
            grad, gW_h, gb_h = head_backward(pred, target, head_x, W_h)
            head_grads[name] = (gW_h, gb_h)

            trainable = name == "A" and step > 1
            fgrads = []
            for s in range(N_STAGES - 1, -1, -1):
                W_s, _ = pv.params[s]
                if trainable:
                    fgrads.append(stage_param_grads(grad, caches[s]))
                grad = stage_backgrad(grad, caches[s], W_s)
            fgrads.reverse()
            per_step_frontend_grads[name] = fgrads if trainable else None

        # A 解冻：推进前端版本
        if per_step_frontend_grads["A"] is not None:
            pv = store.get(version_ptr["A"])
            new_params = [(W.copy(), b.copy()) for W, b in pv.params]
            sgd_update(new_params, per_step_frontend_grads["A"], lr)
            version_ptr["A"] = store.append_version(new_params)
        for name in ("A", "B"):
            sgd_update([tuple(heads[name])], [head_grads[name]], lr)

        cp = {"step": step, "tasks": {}}
        for name in ("A", "B"):
            pv = store.get(version_ptr[name])
            cp["tasks"][name] = {
                "frontend_version": version_ptr[name],
                "frontend_digest": pv.digest[:12],
                "head_digest": weights_fingerprint(heads[name])[:12],
            }
        checkpoints.append(cp)

    latest = store.get(store.latest)
    return {
        "activations": activations,
        "used_versions": used_versions,
        "checkpoints": checkpoints,
        "final_frontend_digest": latest.digest,
        "final_head_digests": {
            name: weights_fingerprint(heads[name]) for name in ("A", "B")
        },
        "param_versions": sorted(store._versions),
        "config_digest": config_digest(),
    }
