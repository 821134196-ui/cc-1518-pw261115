"""版本化参数表测试。"""

import unittest

from pipeline_cache.model import ParamStore, init_frontend, sgd_update


class TestParamStore(unittest.TestCase):
    def test_versions_are_immutable_snapshots(self):
        store = ParamStore(init_frontend(seed=1))
        v0 = store.get(0)
        W0_before = v0.params[0][0].copy()

        new_params = [(W.copy(), b.copy()) for W, b in v0.params]
        sgd_update(new_params,
                   [[W * 0.1, b * 0.1] for W, b in new_params], lr=0.1)
        v1 = store.append_version(new_params)

        self.assertEqual(v1, 1)
        # 旧版本快照不被新版本更新影响
        self.assertTrue((store.get(0).params[0][0] == W0_before).all())
        self.assertNotEqual(store.get(0).digest, store.get(1).digest)

    def test_stage_digest_changes_after_update(self):
        store = ParamStore(init_frontend(seed=2))
        d0 = store.stage_digest(0, 0)
        new_params = [(W.copy(), b.copy()) for W, b in store.get(0).params]
        new_params[0] = (new_params[0][0] + 1.0, new_params[0][1])
        store.append_version(new_params)
        self.assertNotEqual(store.stage_digest(1, 0), d0)
        self.assertEqual(store.stage_digest(1, 1), store.stage_digest(0, 1))

    def test_sweep_reclaims_only_unreferenced_versions(self):
        store = ParamStore(init_frontend(seed=3))
        for _ in range(3):
            new_params = [(W.copy(), b.copy())
                          for W, b in store.get(store.latest).params]
            new_params[0] = (new_params[0][0] + 0.5, new_params[0][1])
            store.append_version(new_params)
        self.assertEqual(sorted(store._versions), [0, 1, 2, 3])

        # v1 仍被某缓存条目按全局摘要引用：保留；v2 无引用：回收
        referenced = {store.get(1).digest}
        removed = store.sweep(referenced)
        self.assertEqual(removed, [2])
        self.assertEqual(sorted(store._versions), [0, 1, 3])
        # v0 与最新版本永不回收
        self.assertIn(0, store._versions)
        self.assertIn(3, store._versions)


if __name__ == "__main__":
    unittest.main()
