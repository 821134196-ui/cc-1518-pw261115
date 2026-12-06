"""命令行入口：三模式对照 + 逐步核对 + 引用篡改危害演示。

运行：python3 -m pipeline_cache.experiments
"""

from __future__ import annotations

from .cache import Mode
from .verify import run_all_modes


def main(n_steps: int = 4, capacity: int = 12):
    report = run_all_modes(n_steps=n_steps, capacity=capacity)

    print("=" * 78)
    print("本地流水线训练实验：共享冻结前端 + 版本化激活缓存")
    print("=" * 78)

    # 逐步事件表（以 ETERNAL 为基准，三模式事件应完全一致）
    result = report["modes"][Mode.ETERNAL.value]["result"]
    print("\n[逐步事件] task / step / stage / 事件 / 版本键 / 激活摘要 / 参数版本")
    for (task, step, stage, key, digest, pver, event) in result.activation_table:
        print(f"  {task} s{step} st{stage}  {event:<9} key={key} "
              f"act={digest}  frontend=v{pver}")

    print("\n[每步权重核对点]")
    for cp in result.weight_checkpoints:
        row = cp["tasks"]
        print(f"  step{cp['step']}: "
              f"A(v{row['A']['frontend_version']}, {row['A']['frontend_digest']}, "
              f"head {row['A']['head_digest']})  "
              f"B(v{row['B']['frontend_version']}, {row['B']['frontend_digest']}, "
              f"head {row['B']['head_digest']})")

    print("\n[缓存行为对照]")
    header = f"  {'模式':<9}{'命中':>6}{'未命中':>8}{'提交':>6}{'淘汰':>6}{'重算':>6}{'现存条目':>10}"
    print(header)
    for mode in (Mode.COPY, Mode.REF, Mode.ETERNAL):
        r = report["modes"][mode.value]["result"]
        s = r.cache_snapshot
        print(f"  {mode.value:<9}{s['n_hits']:>6}{s['n_misses']:>8}"
              f"{s['n_commits']:>6}{s['n_evictions']:>6}"
              f"{s['n_recomputes']:>6}{s['n_entries']:>10}")

    print("\n[最终权重 sha256（三模式必须相同，且等于独立基准真相）]")
    truth = report["truth"]
    print(f"  前端最终版本: {result.final_frontend_digest}")
    for name in ("A", "B"):
        print(f"  head {name}:      {result.final_head_digests[name]}")
    assert result.final_frontend_digest == truth["final_frontend_digest"]

    print("\n[早拷贝 vs 按引用保留：原地篡改对照]")
    print(f"  REF : {report['hazard']['ref']}")
    print(f"  COPY: {report['hazard']['copy']}")

    print("\n[参数版本保留] ETERNAL 保留版本:",
          result.param_versions_kept,
          " 基准真相版本:", truth["param_versions"])

    print("\n[核对结论]")
    if report["failures"]:
        for name, detail in report["failures"]:
            print(f"  失败: {name} -- {detail}")
        raise SystemExit(1)
    print("  全部激活、逐步权重、最终权重与独立基准真相逐字节一致 ✓")
    print("  跨任务复用、解冻后版本分叉、借用保护、LRU 淘汰均符合预期 ✓")


if __name__ == "__main__":
    main()
