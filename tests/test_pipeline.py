"""流水线端到端测试：三模式与独立基准真相对照。"""

import unittest

from pipeline_cache.cache import Mode
from pipeline_cache.factory import build_experiment
from pipeline_cache.ground_truth import run_ground_truth
from pipeline_cache.verify import verify_run


class TestPipeline(unittest.TestCase):
    def test_all_modes_match_ground_truth(self):
        truth = run_ground_truth(n_steps=4)
        for mode in (Mode.COPY, Mode.REF, Mode.ETERNAL):
            with self.subTest(mode=mode.value):
                pipe = build_experiment(mode, capacity=12)
                result = pipe.run(4)
                failures = []
                verify_run(result, truth, failures)
                self.assertEqual(failures, [])

    def test_shared_batch_reuses_other_task_activations(self):
        pipe = build_experiment(Mode.ETERNAL)
        result = pipe.run(4)
        step1 = [e for e in result.events if e.step == 1]
        for s in range(3):
            a = next(e for e in step1 if e.task == "A" and e.stage == s)
            b = next(e for e in step1 if e.task == "B" and e.stage == s)
            self.assertEqual(a.event, "miss")
            self.assertEqual(b.event, "hit")
            self.assertEqual(a.activation_digest, b.activation_digest)
            self.assertEqual(a.key, b.key)

    def test_unfreeze_forks_versions(self):
        pipe = build_experiment(Mode.ETERNAL)
        result = pipe.run(4)
        # 事件在该步权重更新前产生：step2 仍按 v0 计算、其结束后生成
        # v1，因此 step3 起的事件可见新版本；B 始终 v0
        a_after = [e for e in result.events if e.task == "A" and e.step >= 3]
        b_events = [e for e in result.events if e.task == "B"]
        self.assertTrue(all(e.param_version >= 1 for e in a_after))
        self.assertTrue(all(e.param_version == 0 for e in b_events))
        # 权重核对点记录每步“结束后”的版本：step2 结束 A 已在 v1
        cp2 = next(c for c in result.weight_checkpoints if c["step"] == 2)
        self.assertEqual(cp2["tasks"]["A"]["frontend_version"], 1)
        self.assertEqual(cp2["tasks"]["B"]["frontend_version"], 0)
        # 同一步内 A/B 同 stage 的版本键必须不同（参数摘要不同）
        for s in range(3):
            a = next(e for e in result.events
                     if e.task == "A" and e.step == 2 and e.stage == s)
            b = next(e for e in result.events
                     if e.task == "B" and e.step == 2 and e.stage == s)
            self.assertNotEqual(a.key, b.key)

    def test_capacity_bounded_modes_evict_eternal_keeps_all(self):
        bounded = build_experiment(Mode.COPY, capacity=8).run(4)
        eternal = build_experiment(Mode.ETERNAL).run(4)
        self.assertGreater(bounded.cache_snapshot["n_evictions"], 0)
        self.assertEqual(eternal.cache_snapshot["n_evictions"], 0)
        # 淘汰不影响最终结果
        self.assertEqual(bounded.final_frontend_digest,
                         eternal.final_frontend_digest)
        self.assertEqual(bounded.final_head_digests,
                         eternal.final_head_digests)

    def test_determinism_across_runs(self):
        r1 = build_experiment(Mode.REF, capacity=12).run(4)
        r2 = build_experiment(Mode.REF, capacity=12).run(4)
        self.assertEqual(
            [row[:5] for row in r1.activation_table],
            [row[:5] for row in r2.activation_table],
        )
        self.assertEqual(r1.final_head_digests, r2.final_head_digests)


if __name__ == "__main__":
    unittest.main()
