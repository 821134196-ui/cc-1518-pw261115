"""三模式对照与逐步核对。

核对维度
========
1. 激活：每个 (任务, 步, 级) 的内容摘要与独立基准真相对照；
2. 权重：每步结束的前端版本摘要、head 摘要与基准真相对照；
3. 最终权重：前端最终版本与两个 head 的完整 sha256；
4. 缓存行为：命中/未命中/重算/淘汰计数，以及跨任务共享复用事实；
5. 引用危害：REF 模式原地篡改 -> CacheCorruptionError；COPY 模式
   同样篡改不影响缓存（早拷贝隔离）。
"""

from __future__ import annotations

import numpy as np

from .cache import ActivationCache, CacheCorruptionError, Mode
from .factory import CONFIG_DIGEST, build_experiment
from .ground_truth import run_ground_truth
from .keys import VersionKey
from .pipeline import N_STAGES


def _check(name: str, ok: bool, detail: str, failures: list):
    failures.append((name, detail)) if not ok else None
    return ok


def verify_run(result, truth, failures):
    # 1) 激活逐级核对
    for (task, step, stage, key_short, digest, pver, event) in result.activation_table:
        t_digest = truth["activations"][(task, step, stage)]
        _check(
            f"激活 {task} step{step} stage{stage}",
            digest == t_digest[:12],
            f"got {digest} expected {t_digest[:12]} ({event})",
            failures,
        )
        t_ver = truth["used_versions"][(task, step)]
        _check(
            f"版本 {task} step{step} stage{stage}",
            pver == t_ver,
            f"got v{pver} expected v{t_ver}",
            failures,
        )

    # 2) 每步权重核对
    for cp, t_cp in zip(result.weight_checkpoints, truth["checkpoints"]):
        for name in ("A", "B"):
            got, exp = cp["tasks"][name], t_cp["tasks"][name]
            _check(
                f"权重 step{cp['step']} {name} 前端",
                got["frontend_digest"] == exp["frontend_digest"]
                and got["frontend_version"] == exp["frontend_version"],
                f"got {got} expected {exp}",
                failures,
            )
            _check(
                f"权重 step{cp['step']} {name} head",
                got["head_digest"] == exp["head_digest"],
                f"got {got['head_digest']} expected {exp['head_digest']}",
                failures,
            )

    # 3) 最终权重完整摘要
    _check("最终前端权重",
           result.final_frontend_digest == truth["final_frontend_digest"],
           f"got {result.final_frontend_digest[:12]} "
           f"expected {truth['final_frontend_digest'][:12]}", failures)
    for name in ("A", "B"):
        _check(f"最终 head {name}",
               result.final_head_digests[name] == truth["final_head_digests"][name],
               "head 摘要不一致", failures)


def run_all_modes(n_steps: int = 4, capacity: int = 12) -> dict:
    truth = run_ground_truth(n_steps)
    assert truth["config_digest"] == CONFIG_DIGEST

    report = {"truth": truth, "modes": {}, "failures": []}
    for mode in (Mode.COPY, Mode.REF, Mode.ETERNAL):
        pipe = build_experiment(mode, capacity=capacity)
        result = pipe.run(n_steps)
        before = len(report["failures"])
        verify_run(result, truth, report["failures"])
        report["modes"][mode.value] = {
            "result": result,
            "ok": len(report["failures"]) == before,
        }

    # 4) 三模式两两之间激活/权重也必须完全相同
    refs = {m: r["result"] for m, r in report["modes"].items()}
    base = refs[Mode.ETERNAL.value].activation_table
    for m in (Mode.COPY.value, Mode.REF.value):
        for row_a, row_b in zip(base, refs[m].activation_table):
            _check(f"跨模式激活 {m}", row_a[:5] == row_b[:5],
                   f"{row_a} != {row_b}", report["failures"])

    # 5) 共享复用事实：第 1 步两任务同输入同参数版本，B 应命中 A 的结果
    step1 = [e for e in refs[Mode.ETERNAL.value].events if e.step == 1]
    a_events = {e.stage: e.event for e in step1 if e.task == "A"}
    b_events = {e.stage: e.event for e in step1 if e.task == "B"}
    for s in range(N_STAGES):
        _check(f"跨任务复用 stage{s}",
               a_events[s] == "miss" and b_events[s] == "hit",
               f"A={a_events[s]} B={b_events[s]}", report["failures"])

    # 解冻后 A 的新版本在下一步事件中必为未命中；B 始终停在 v0
    snap_events = refs[Mode.ETERNAL.value].events
    a_after = [e for e in snap_events if e.task == "A" and e.step >= 3]
    b_after = [e for e in snap_events if e.task == "B" and e.step >= 2]
    _check("解冻后 A 新版本事件全部未命中",
           all(e.event == "miss" for e in a_after),
           str([e.event for e in a_after]), report["failures"])
    _check("B 始终使用 v0",
           all(e.param_version == 0 for e in b_after),
           str(set(e.param_version for e in b_after)), report["failures"])

    report["hazard"] = mutation_hazard_demo()
    return report


def mutation_hazard_demo() -> dict:
    """对照早拷贝与按引用保留在原地篡改下的行为。"""
    out = {}
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3, 3))
    key = VersionKey(0, "in", "p", CONFIG_DIGEST)

    # REF：按引用保留，命中校验打开，篡改后立即被抓到
    cache_ref = ActivationCache(Mode.REF, capacity=4, verify_on_hit=True)
    _, lease = cache_ref.acquire(key, worker_id=1)
    payload = cache_ref.commit(lease, x, "in", "p", CONFIG_DIGEST)
    cache_ref.release(lease)
    got_ref, lease2 = cache_ref.acquire(key, worker_id=2)
    got_ref[0, 0] += 999.0  # 借用方原地改写 —— 直接改到了缓存本体
    cache_ref.release(lease2)
    try:
        cache_ref.acquire(key, worker_id=3)
        out["ref"] = "未检测到篡改（异常！）"
    except CacheCorruptionError as exc:
        out["ref"] = f"已检测到污染并拒绝复用：{exc}"

    # COPY：早拷贝，篡改只影响借用方的副本
    cache_cp = ActivationCache(Mode.COPY, capacity=4, verify_on_hit=True)
    _, lease = cache_cp.acquire(key, worker_id=1)
    cache_cp.commit(lease, x, "in", "p", CONFIG_DIGEST)
    cache_cp.release(lease)
    got_cp, lease2 = cache_cp.acquire(key, worker_id=2)
    got_cp[0, 0] += 999.0
    cache_cp.release(lease2)
    got_again, lease3 = cache_cp.acquire(key, worker_id=3)
    cache_cp.release(lease3)
    out["copy"] = (
        "缓存未受影响" if np.array_equal(got_again, x)
        else "缓存被污染（异常！）"
    )
    return out
