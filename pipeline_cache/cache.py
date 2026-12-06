"""共享激活缓存：版本键、借用/释放、淘汰与进程恢复语义。

三态条目
========
    EMPTY      曾失败/被重置，下一次查找触发重算
    COMPUTING  已被某个 worker 借用计算，协调者崩溃或 worker 死亡时回收
    READY      结果已提交，可被任意任务按版本键借用

借用/释放（租约）
=================
* acquire 命中 READY -> refcount += 1，返回 Lease；未命中 -> 建立
  COMPUTING 条目并返回 (None, lease)，调用方负责计算后 commit。
* release -> refcount -= 1；refcount > 0 的条目禁止淘汰（另一条任务
  仍在用的旧版本因此天然受保护）。
* LRU 只在 refcount == 0 的 READY 条目间进行；容量不足且没有可淘汰
  条目时抛出 CapacityError（调用方应增大容量而非破坏借用）。

恢复语义（worker 丢失）
=======================
* recover_worker(worker_id)：该 worker 名下全部租约回收；COMPUTING
  条目重置为 EMPTY，下一次 acquire 幂等重算；READY 条目保持不动。
* 重算提交时做摘要校验（见 commit），与原键不符即 CacheCorruptionError，
  保证“重算必须产出同一版本键下的同一内容”。

三种保留模式
============
* COPY    早拷贝：借取/提交都复制数组，调用方原地改写不影响缓存。
* REF     按引用保留：零拷贝，调用方原地篡改会在提交校验/复用复算时
          被摘要校验抓到（CacheCorruptionError）。
* ETERNAL 跑完不断开：只增不删，release 不触发淘汰，作为逐步核对的
          基准真相（ground truth）。
"""

from __future__ import annotations

import enum
import itertools
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .keys import VersionKey
from .tensor import fingerprint


class Mode(enum.Enum):
    COPY = "copy"
    REF = "ref"
    ETERNAL = "eternal"


class EntryState(enum.Enum):
    EMPTY = "empty"
    COMPUTING = "computing"
    READY = "ready"


class CacheCorruptionError(RuntimeError):
    """重算/提交内容与版本键声明的输入或参数不一致。"""


class CapacityError(RuntimeError):
    """容量不足且所有条目都被借用，无法淘汰。"""


@dataclass
class Lease:
    lease_id: int
    key: VersionKey
    worker_id: int
    is_compute_lease: bool  # True=计算租约(未命中)，False=命中借用
    is_waiter: bool = False  # True=等待他人计算完成，不持有引用计数


@dataclass
class _Entry:
    key: VersionKey
    state: EntryState
    array: Optional[np.ndarray] = None
    array_digest: Optional[str] = None
    refcount: int = 0
    workers: set = field(default_factory=set)
    ever_ready: bool = False  # 是否曾经 READY（用于重算核对演示）


class ActivationCache:
    """线程安全的版本化激活缓存（由协调者进程持有）。"""

    def __init__(self, mode: Mode, capacity: Optional[int] = None,
                 verify_on_hit: bool = False):
        self.mode = mode
        self.capacity = capacity  # None 表示不限容量
        # REF 模式下打开后，每次命中都重新摘要并与入库摘要比对：
        # 借用方若原地篡改了按引用保留的数组，立刻暴露（而不是等重算）。
        self.verify_on_hit = verify_on_hit
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._leases: dict[int, Lease] = {}
        self._lease_seq = itertools.count(1)
        # 计数器，便于实验报告
        self.n_hits = 0
        self.n_misses = 0
        self.n_evictions = 0
        self.n_recomputes = 0
        self.n_crash_recomputes = 0  # 计算中 worker 丢失导致的重算
        self.n_commits = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # 借用
    # ------------------------------------------------------------------
    def acquire(
        self, key: VersionKey, worker_id: int
    ) -> tuple[Optional[np.ndarray], Lease]:
        """按版本键借取激活。

        命中 READY：返回 (数组, 借用租约)。
        否则：建立/复用 COMPUTING 条目，返回 (None, 计算租约)，
        调用方计算完成后必须 commit；计算中途若 worker 丢失，由
        recover_worker 回收并重算。
        """
        k = key.digest()
        with self._lock:
            e = self._entries.get(k)
            if e is None:
                self._evict_if_needed()
                e = _Entry(key=key, state=EntryState.EMPTY)
                self._entries[k] = e

            if e.state is EntryState.READY:
                self.n_hits += 1
                if self.verify_on_hit:
                    actual = fingerprint(e.array)
                    if actual != e.array_digest:
                        raise CacheCorruptionError(
                            "命中校验失败：按引用保留的数组内容与入库摘要"
                            "不一致，疑似被借用方原地篡改"
                        )
                e.refcount += 1
                e.workers.add(worker_id)
                self._entries.move_to_end(k)  # LRU 最近使用沉到末尾
                lease = Lease(next(self._lease_seq), key, worker_id, False)
                self._leases[lease.lease_id] = lease
                payload = e.array
                if self.mode is Mode.COPY:
                    payload = payload.copy()
                return payload, lease

            if e.state is EntryState.COMPUTING:
                # 另一个 worker 正在计算同一版本键：等待者不持有引用、
                # 不可提交，稍后重新 acquire 即可命中（或在恢复后重算）。
                self.n_misses += 1
                lease = Lease(next(self._lease_seq), key, worker_id,
                              True, is_waiter=True)
                self._leases[lease.lease_id] = lease
                return None, lease

            # EMPTY：本 worker 负责计算
            assert e.state is EntryState.EMPTY
            if e.ever_ready:
                self.n_recomputes += 1  # 曾经有过结果、因进程丢失而重算
            self.n_misses += 1
            e.state = EntryState.COMPUTING
            e.refcount += 1
            e.workers.add(worker_id)
            lease = Lease(next(self._lease_seq), key, worker_id, True)
            self._leases[lease.lease_id] = lease
            return None, lease

    # ------------------------------------------------------------------
    # 提交 / 释放
    # ------------------------------------------------------------------
    def commit(
        self,
        lease: Lease,
        array: np.ndarray,
        input_digest: str,
        param_digest: str,
        config_digest: str,
    ) -> np.ndarray:
        """提交计算结果并转为 READY；同时完成本次计算租约的借用。

        会重新计算数组摘要，并校验数组内容与版本键声明的输入/参数/配置
        一致（版本键不可变，这里直接比对其字段），任何不一致都按缓存
        损坏处理 —— 进程丢失后的重算必须逐字节复现原结果。
        """
        with self._lock:
            if lease.lease_id not in self._leases:
                raise RuntimeError(f"租约 {lease.lease_id} 已失效，不能提交")
            k = lease.key.digest()
            e = self._entries[k]
            if lease.is_waiter:
                raise RuntimeError("等待租约不允许提交，请重新 acquire")
            if lease.key.input_digest != input_digest:
                raise CacheCorruptionError("提交时输入摘要与版本键不符")
            if lease.key.param_digest != param_digest:
                raise CacheCorruptionError("提交时参数摘要与版本键不符")
            if lease.key.config_digest != config_digest:
                raise CacheCorruptionError("提交时配置摘要与版本键不符")

            d = fingerprint(array)
            if e.state is not EntryState.COMPUTING:
                raise CacheCorruptionError(
                    f"条目状态为 {e.state}，不允许提交"
                )
            if e.ever_ready and e.array_digest is not None and d != e.array_digest:
                # 重算结果与历史结果不一致：确定性被破坏（例如 REF 模式
                # 下有人原地篡改了被缓存的数组）。
                raise CacheCorruptionError(
                    "重算结果与该版本键的历史结果不一致，缓存已被污染"
                )

            stored = array if self.mode is not Mode.COPY else array.copy()
            e.array = stored
            e.array_digest = d
            e.state = EntryState.READY
            e.ever_ready = True
            self.n_commits += 1
            # commit 同时意味着该 worker 开始持有 READY 结果的借用，
            # 保持 refcount=1，直到它 release。
            payload = stored
            if self.mode is Mode.COPY:
                payload = stored.copy()
            return payload

    def release(self, lease: Lease) -> None:
        """归还借用。等待租约不持有引用，只做注销；ETERNAL 永不淘汰。"""
        with self._lock:
            active = self._leases.pop(lease.lease_id, None)
            if active is None or active.is_waiter:
                return  # 幂等：worker 恢复时可能已被统一回收
            k = lease.key.digest()
            e = self._entries.get(k)
            if e is None:
                return
            e.refcount = max(0, e.refcount - 1)
            e.workers.discard(lease.worker_id)

    # ------------------------------------------------------------------
    # 淘汰
    # ------------------------------------------------------------------
    def _evict_if_needed(self) -> None:
        if self.mode is Mode.ETERNAL or self.capacity is None:
            return
        # 只淘汰 refcount == 0 的最久未用 READY 条目
        while len(self._entries) >= self.capacity:
            victim_k = None
            for k, e in self._entries.items():
                if e.state is EntryState.READY and e.refcount == 0:
                    victim_k = k
                    break
            if victim_k is None:
                raise CapacityError(
                    f"缓存容量 {self.capacity} 不足，且所有条目均被借用"
                )
            self._entries.pop(victim_k)
            self.n_evictions += 1

    # ------------------------------------------------------------------
    # 进程丢失恢复
    # ------------------------------------------------------------------
    def recover_worker(self, worker_id: int) -> list[VersionKey]:
        """模拟一个 worker 进程丢失后的缓存恢复。

        * 该 worker 名下租约全部回收（refcount 减去对应借用数）；
        * 它正在计算的 COMPUTING 条目重置为 EMPTY，等待幂等重算；
        * READY 条目一律保留（缓存本身在协调者侧，worker 无状态）。
        返回被重置、需要重算的版本键列表。
        """
        reset_keys: list[VersionKey] = []
        with self._lock:
            dead = [
                lid
                for lid, lease in self._leases.items()
                if lease.worker_id == worker_id
            ]
            for lid in dead:
                lease = self._leases.pop(lid)
                if lease.is_waiter:
                    continue  # 等待租约不持有引用
                k = lease.key.digest()
                e = self._entries.get(k)
                if e is None:
                    continue
                e.refcount = max(0, e.refcount - 1)
                e.workers.discard(worker_id)
                if e.state is EntryState.COMPUTING and e.refcount == 0:
                    e.state = EntryState.EMPTY
                    e.array = None
                    self.n_crash_recomputes += 1
                    reset_keys.append(e.key)
        return reset_keys

    # ------------------------------------------------------------------
    # 观测接口
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            states = {}
            for k, e in self._entries.items():
                states[k[:10]] = {
                    "state": e.state.value,
                    "refcount": e.refcount,
                    "stage": e.key.stage,
                    "digest": e.array_digest[:10] if e.array_digest else None,
                }
            return {
                "mode": self.mode.value,
                "capacity": self.capacity,
                "n_entries": len(self._entries),
                "n_hits": self.n_hits,
                "n_misses": self.n_misses,
                "n_commits": self.n_commits,
                "n_evictions": self.n_evictions,
                "n_recomputes": self.n_recomputes,
                "n_crash_recomputes": self.n_crash_recomputes,
                "active_leases": len(self._leases),
                "entries": states,
            }

    def has_key(self, key: VersionKey) -> bool:
        with self._lock:
            return key.digest() in self._entries

    def entry_state(self, key: VersionKey) -> Optional[EntryState]:
        with self._lock:
            e = self._entries.get(key.digest())
            return e.state if e else None

    def known_digests(self) -> set[str]:
        """所有曾经提交过的版本键（含已淘汰），用于全局核对。"""
        with self._lock:
            return {k for k, e in self._entries.items() if e.ever_ready}

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
