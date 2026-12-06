"""缓存核心语义单元测试。"""

import unittest

import numpy as np

from pipeline_cache.cache import (
    ActivationCache,
    CacheCorruptionError,
    CapacityError,
    EntryState,
    Mode,
)
from pipeline_cache.keys import VersionKey


def make_key(stage=0, input_digest="in", param_digest="p"):
    return VersionKey(stage, input_digest, param_digest, "cfg")


class TestCacheSemantics(unittest.TestCase):
    def setUp(self):
        self.arr = np.arange(12, dtype=np.float64).reshape(3, 4)

    def test_miss_commit_hit(self):
        cache = ActivationCache(Mode.REF, capacity=4)
        key = make_key()
        payload, lease = cache.acquire(key, worker_id=1)
        self.assertIsNone(payload)
        self.assertIs(cache.entry_state(key), EntryState.COMPUTING)
        got = cache.commit(lease, self.arr, "in", "p", "cfg")
        self.assertIs(cache.entry_state(key), EntryState.READY)
        self.assertTrue(np.array_equal(got, self.arr))
        cache.release(lease)

        again, lease2 = cache.acquire(key, worker_id=2)
        self.assertEqual(cache.n_hits, 1)
        self.assertTrue(np.array_equal(again, self.arr))
        cache.release(lease2)

    def test_version_key_isolates_input_and_params(self):
        cache = ActivationCache(Mode.ETERNAL)
        k1 = make_key(input_digest="in-a", param_digest="p0")
        k2 = make_key(input_digest="in-b", param_digest="p0")  # 输入不同
        k3 = make_key(input_digest="in-a", param_digest="p1")  # 参数不同
        k4 = make_key(input_digest="in-a", param_digest="p0")  # 完全一致
        for k in (k1, k2, k3):
            _, lease = cache.acquire(k, 1)
            cache.commit(lease, self.arr,
                         k.input_digest, k.param_digest, k.config_digest)
            cache.release(lease)
        # 完全一致的 k4 命中，输入或参数任一不同的都是独立条目
        _, lease = cache.acquire(k4, 2)
        cache.release(lease)
        self.assertEqual(cache.n_hits, 1)
        self.assertEqual(len(cache), 3)
        for k in (k2, k3):
            _, lease = cache.acquire(k, 2)
            cache.release(lease)
        self.assertEqual(cache.n_hits, 3)

    def test_borrowed_entry_not_evicted(self):
        cache = ActivationCache(Mode.REF, capacity=2)
        leases = []
        for i in range(2):
            key = make_key(stage=i, input_digest=f"in{i}")
            _, lease = cache.acquire(key, 1)
            cache.commit(lease, self.arr, f"in{i}", "p", "cfg")
            leases.append(lease)  # 两个条目都被借用、不释放
        with self.assertRaises(CapacityError):
            key3 = make_key(stage=2, input_digest="in2")
            cache.acquire(key3, 1)
        # 释放一个之后即可淘汰
        cache.release(leases[0])
        key3 = make_key(stage=2, input_digest="in2")
        _, lease3 = cache.acquire(key3, 1)
        cache.commit(lease3, self.arr, "in2", "p", "cfg")
        self.assertEqual(cache.n_evictions, 1)
        cache.release(lease3)
        cache.release(leases[1])

    def test_lru_eviction_order(self):
        cache = ActivationCache(Mode.REF, capacity=2)
        keys = [make_key(stage=i, input_digest=f"in{i}") for i in range(2)]
        for k in keys:
            _, l = cache.acquire(k, 1)
            cache.commit(l, self.arr, k.input_digest, "p", "cfg")
            cache.release(l)
        # 重新借用 key0，使 key1 成为最久未用
        _, l = cache.acquire(keys[0], 1)
        cache.release(l)
        k2 = make_key(stage=2, input_digest="in2")
        _, l = cache.acquire(k2, 1)
        cache.commit(l, self.arr, "in2", "p", "cfg")
        cache.release(l)
        self.assertIsNone(cache.entry_state(keys[1]))  # key1 被淘汰
        self.assertIs(cache.entry_state(keys[0]), EntryState.READY)

    def test_recover_during_compute_resets_entry(self):
        cache = ActivationCache(Mode.REF, capacity=4)
        key = make_key()
        _, lease = cache.acquire(key, worker_id=1)
        reset = cache.recover_worker(1)
        self.assertEqual(reset, [key])
        self.assertIs(cache.entry_state(key), EntryState.EMPTY)
        self.assertEqual(cache.snapshot()["active_leases"], 0)
        self.assertEqual(cache.n_crash_recomputes, 1)
        # 重算：不同内容提交到同一版本键，ever_ready 为 False 时允许
        _, lease2 = cache.acquire(key, worker_id=2)
        out = cache.commit(lease2, self.arr, "in", "p", "cfg")
        cache.release(lease2)
        self.assertTrue(np.array_equal(out, self.arr))

    def test_recover_preserves_ready_and_reclaims_lease(self):
        cache = ActivationCache(Mode.REF, capacity=4)
        key = make_key()
        _, lease = cache.acquire(key, worker_id=1)
        cache.commit(lease, self.arr, "in", "p", "cfg")  # 仍被借用
        cache.recover_worker(1)
        self.assertIs(cache.entry_state(key), EntryState.READY)
        self.assertEqual(cache.snapshot()["active_leases"], 0)
        # 新 worker 直接命中
        _, lease2 = cache.acquire(key, worker_id=2)
        self.assertEqual(cache.n_hits, 1)
        cache.release(lease2)

    def test_recompute_with_different_content_detected(self):
        cache = ActivationCache(Mode.REF, capacity=4)
        key = make_key()
        _, lease = cache.acquire(key, 1)
        cache.commit(lease, self.arr, "in", "p", "cfg")
        cache.release(lease)
        # 模拟条目丢失后重算，但结果不同 -> 确定性/完整性被破坏
        cache.recover_worker(9)  # 无租约，无副作用
        # 手动置 EMPTY 模拟协调者侧条目失效
        e = cache._entries[key.digest()]
        e.state = EntryState.EMPTY
        _, lease2 = cache.acquire(key, 2)
        with self.assertRaises(CacheCorruptionError):
            cache.commit(lease2, self.arr + 1.0, "in", "p", "cfg")

    def test_ref_mutation_detected_on_hit(self):
        cache = ActivationCache(Mode.REF, capacity=4, verify_on_hit=True)
        key = make_key()
        _, lease = cache.acquire(key, 1)
        cache.commit(lease, self.arr, "in", "p", "cfg")
        cache.release(lease)
        got, lease2 = cache.acquire(key, 2)
        got[0, 0] = 999.0
        cache.release(lease2)
        with self.assertRaises(CacheCorruptionError):
            cache.acquire(key, 3)

    def test_copy_mode_isolates_mutation(self):
        cache = ActivationCache(Mode.COPY, capacity=4, verify_on_hit=True)
        key = make_key()
        _, lease = cache.acquire(key, 1)
        cache.commit(lease, self.arr, "in", "p", "cfg")
        cache.release(lease)
        got, lease2 = cache.acquire(key, 2)
        got[0, 0] = 999.0
        cache.release(lease2)
        again, lease3 = cache.acquire(key, 3)
        cache.release(lease3)
        self.assertTrue(np.array_equal(again, self.arr))

    def test_concurrent_compute_waiter_does_not_hold_reference(self):
        cache = ActivationCache(Mode.REF, capacity=4)
        key = make_key()
        _, lease1 = cache.acquire(key, worker_id=1)      # 计算租约
        _, waiter = cache.acquire(key, worker_id=2)      # 等待租约
        self.assertTrue(waiter.is_waiter)
        snap = cache.snapshot()
        self.assertEqual(snap["active_leases"], 2)
        # 等待者释放不影响计算者的引用
        cache.release(waiter)
        entry = cache._entries[key.digest()]
        self.assertEqual(entry.refcount, 1)
        # 计算者丢失：等待租约已注销，COMPUTING 正常重置
        reset = cache.recover_worker(1)
        self.assertEqual(reset, [key])
        self.assertIs(cache.entry_state(key), EntryState.EMPTY)
        # 等待租约不允许提交
        _, lease2 = cache.acquire(key, worker_id=3)
        self.assertFalse(lease2.is_waiter)
        cache.commit(lease2, self.arr, "in", "p", "cfg")
        cache.release(lease2)

    def test_commit_rejects_waiter_lease(self):
        cache = ActivationCache(Mode.ETERNAL)
        key = make_key()
        _, lease1 = cache.acquire(key, 1)
        _, waiter = cache.acquire(key, 2)
        with self.assertRaises(RuntimeError):
            cache.commit(waiter, self.arr, "in", "p", "cfg")
        cache.release(waiter)
        cache.commit(lease1, self.arr, "in", "p", "cfg")
        cache.release(lease1)

    def test_eternal_never_evicts(self):
        cache = ActivationCache(Mode.ETERNAL)
        for i in range(10):
            k = make_key(stage=i, input_digest=f"in{i}")
            _, l = cache.acquire(k, 1)
            cache.commit(l, self.arr, f"in{i}", "p", "cfg")
            cache.release(l)
        self.assertEqual(len(cache), 10)
        self.assertEqual(cache.n_evictions, 0)

    def test_commit_rejects_wrong_key_fields(self):
        cache = ActivationCache(Mode.ETERNAL)
        key = make_key()
        _, lease = cache.acquire(key, 1)
        with self.assertRaises(CacheCorruptionError):
            cache.commit(lease, self.arr, "tampered-input", "p", "cfg")


if __name__ == "__main__":
    unittest.main()
