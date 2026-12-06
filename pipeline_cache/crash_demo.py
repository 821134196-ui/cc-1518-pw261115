"""进程丢失与重算演示（真实多进程）。

架构
====
* 协调者（本进程）持有 ActivationCache 与参数版本表，worker 无状态；
* worker 子进程通过 Pipe 接收 (stage, 输入, W, b)，回传激活与摘要；
* 协调者在提交前/借用中途 kill 掉 worker，调用 recover_worker 验证：
    演示 1：COMPUTING 条目 -> EMPTY，重启 worker 重算，摘要与
            协调者本地直算结果逐字节一致（幂等重算）；
    演示 2：READY 条目被已死亡 worker 借用 -> 租约回收、refcount
            归零，条目本身保留，新 worker 直接命中、不重算；
    演示 3：worker 重启后先重新同步当前参数版本，再服务请求。

运行：python3 -m pipeline_cache.crash_demo
"""

from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from .cache import ActivationCache, EntryState, Mode
from .keys import VersionKey
from .model import config_digest, init_frontend, make_batch, stage_forward
from .tensor import fingerprint

CFG = config_digest()


def worker_main(conn):
    """无状态 worker：只做确定性前向计算。"""
    pid = os.getpid()
    sync_count = 0
    while True:
        msg = conn.recv()
        kind = msg[0]
        if kind == "shutdown":
            conn.send(("bye", pid, sync_count))
            return
        if kind == "sync_params":
            sync_count += 1
            conn.send(("synced", pid, sync_count))
        elif kind == "compute":
            _, stage, x, W, b = msg
            y, _ = stage_forward(x, W, b)
            conn.send(("result", pid, stage, y, fingerprint(y)))


class Coordinator:
    def __init__(self):
        self.cache = ActivationCache(Mode.REF, capacity=8)
        frontend = init_frontend()
        self.params_v0 = frontend
        self.ctx = mp.get_context("spawn")
        self.worker, self.conn = self._start_worker()

    def _start_worker(self):
        parent, child = self.ctx.Pipe(duplex=True)
        p = self.ctx.Process(target=worker_main, args=(child,), daemon=True)
        p.start()
        # 恢复语义：新 worker 先同步当前参数版本
        parent.send(("sync_params", self.params_v0))
        assert parent.recv()[0] == "synced"
        return p, parent

    def compute_remotely(self, key, stage, x, W, b, worker_id):
        _, lease = self.cache.acquire(key, worker_id)
        self.conn.send(("compute", stage, x, W, b))
        reply = self.conn.recv()
        assert reply[0] == "result"
        _, pid, _, y, digest = reply
        payload = self.cache.commit(lease, y, key.input_digest,
                                    key.param_digest, key.config_digest)
        assert fingerprint(payload) == digest
        return payload, lease

    def shutdown_worker(self):
        if not self.worker.is_alive():
            return
        try:
            self.conn.send(("shutdown",))
            self.conn.recv()
            self.worker.join(timeout=5)
        except (BrokenPipeError, EOFError):
            self.worker.join(timeout=5)


def demo_compute_loss(c: Coordinator):
    print("\n演示 1：worker 在计算途中丢失 -> COMPUTING 重置 -> 幂等重算")
    x = make_batch(314)
    W, b = c.params_v0[0]
    key = VersionKey(0, fingerprint(x), fingerprint(W) + fingerprint(b), CFG)

    _, lease = c.cache.acquire(key, worker_id=1)
    state_during = c.cache.entry_state(key)
    c.conn.send(("compute", 0, x, W, b))
    # 结果尚未提交，直接杀掉 worker
    c.worker.kill()
    c.worker.join(timeout=5)
    print(f"  计算中条目状态: {state_during.value}，worker(pid={c.worker.pid}) 已 kill")

    reset = c.cache.recover_worker(worker_id=1)
    state_after = c.cache.entry_state(key)
    print(f"  recover_worker 后: 重置键 {len(reset)} 个，条目状态={state_after.value}")
    assert state_after is EntryState.EMPTY
    assert c.cache.snapshot()["active_leases"] == 0

    # 协调者本地直算的期望值
    expected, _ = stage_forward(x, W, b)
    expected_digest = fingerprint(expected)

    # 重启 worker 重算
    c.worker, c.conn = c._start_worker()
    print(f"  新 worker(pid={c.worker.pid}) 已重新同步参数版本并重算")
    payload, lease2 = c.compute_remotely(key, 0, x, W, b, worker_id=3)
    c.cache.release(lease2)
    ok = fingerprint(payload) == expected_digest
    print(f"  重算摘要 == 本地直算摘要: {ok}  "
          f"(crash_recomputes={c.cache.n_crash_recomputes})")
    assert ok
    assert c.cache.n_crash_recomputes == 1


def demo_borrow_loss(c: Coordinator):
    print("\n演示 2：worker 持借用租约时丢失 -> READY 条目保留、租约回收")
    x = make_batch(271)
    W, b = c.params_v0[0]
    key = VersionKey(0, fingerprint(x), fingerprint(W) + fingerprint(b), CFG)

    payload, lease = c.compute_remotely(key, 0, x, W, b, worker_id=1)
    print(f"  条目已 READY，worker 1 持有未释放借用 (refcount=1)")

    c.worker.kill()
    c.worker.join(timeout=5)
    c.cache.recover_worker(worker_id=1)
    state = c.cache.entry_state(key)
    snap = c.cache.snapshot()
    print(f"  recover 后: 状态={state.value}, 活跃租约={snap['active_leases']}")
    assert state is EntryState.READY and snap["active_leases"] == 0

    c.worker, c.conn = c._start_worker()
    got, lease2 = c.cache.acquire(key, worker_id=4)
    print(f"  新 worker 命中既有条目（event 计数 hits={c.cache.n_hits}，"
          f"无重算 recomputes={c.cache.n_recomputes}）")
    c.cache.release(lease2)
    assert np.array_equal(got, payload)


def main():
    print("=" * 78)
    print("进程丢失恢复演示（spawn 真实子进程 + Pipe）")
    print("=" * 78)
    c = Coordinator()
    print(f"  初始 worker pid={c.worker.pid}，参数版本 v0 已同步")
    try:
        demo_compute_loss(c)
        demo_borrow_loss(c)
    finally:
        if c.worker.is_alive():
            c.shutdown_worker()
    print("\n全部恢复语义验证通过 ✓")


if __name__ == "__main__":
    main()
