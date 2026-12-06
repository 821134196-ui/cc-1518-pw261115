"""极简确定性 MLP 与版本化参数表（纯 numpy，float64）。

网络结构
========
    输入(4) -> 前端 stage0(4x8) -> stage1(8x8) -> stage2(8x6)
             -> 各任务私有 head(6x3)
每级 = Linear + ReLU（最后一级前端也带 ReLU），head 为纯 Linear，
损失为对目标的 0.5 * 均方误差（系数 0.5 使梯度形式简洁）。

参数版本表 ParamStore
=====================
协调者持有全部前端参数的不可变快照版本（v0, v1, ...）。任务 A 解冻
前端后，每个训练步产出新版本；任务 B 在追上之前继续按旧版本摘要构造
版本键，因此两条任务在同一段“冻结前端”上的不同版本结果可以安全共存。
旧版本只要还有缓存条目引用其摘要就保留（sweep 时按引用集合回收）。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .tensor import fingerprint


# 模型结构配置；config_digest 参与版本键，结构一变旧键全部失效
MODEL_CONFIG = {
    "in_dim": 4,
    "stage_dims": [8, 8, 6],
    "head_out": 3,
    "act": "relu",
    "loss": "0.5*mse",
    "dtype": "float64",
}


def config_digest() -> str:
    h = hashlib.sha256(repr(sorted(MODEL_CONFIG.items())).encode()).hexdigest()
    return h


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def init_frontend(seed: int = 20261207) -> list[tuple[np.ndarray, np.ndarray]]:
    """初始化前端三级的 (W, b)。同 seed 逐字节确定。"""
    rng = _rng(seed)
    dims = [MODEL_CONFIG["in_dim"], *MODEL_CONFIG["stage_dims"]]
    params = []
    for fan_in, fan_out in zip(dims[:-1], dims[1:]):
        W = rng.normal(scale=0.5, size=(fan_in, fan_out)).astype(np.float64)
        b = rng.normal(scale=0.1, size=fan_out).astype(np.float64)
        params.append((W, b))
    return params


def init_head(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = _rng(seed)
    W = rng.normal(scale=0.5, size=(MODEL_CONFIG["stage_dims"][-1],
                                    MODEL_CONFIG["head_out"])).astype(np.float64)
    b = rng.normal(scale=0.1, size=MODEL_CONFIG["head_out"]).astype(np.float64)
    return W, b


def make_batch(seed: int, n: int = 5) -> np.ndarray:
    """确定性输入批次（float64）。"""
    return _rng(seed).normal(size=(n, MODEL_CONFIG["in_dim"])).astype(np.float64)


def make_target(seed: int, n: int = 5) -> np.ndarray:
    return _rng(seed).normal(size=(n, MODEL_CONFIG["head_out"])).astype(np.float64)


# ----------------------------------------------------------------------
# 前向 / 反向
# ----------------------------------------------------------------------

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def stage_forward(x: np.ndarray, W: np.ndarray, b: np.ndarray):
    """返回 (输出激活, 缓存局部量)。局部量只供本任务反向使用，不进共享缓存。"""
    z = x @ W + b
    y = relu(z)
    return y, (x, z)


def stage_backgrad(grad_out: np.ndarray, cache, W: np.ndarray):
    """ReLU 线性层反向：返回对输入的梯度。"""
    x, z = cache
    grad_z = grad_out * (z > 0)
    grad_x = grad_z @ W.T
    return grad_x


def stage_param_grads(grad_out: np.ndarray, cache):
    x, z = cache
    grad_z = grad_out * (z > 0)
    grad_W = x.T @ grad_z
    grad_b = grad_z.sum(axis=0)
    return grad_W, grad_b


def head_forward(x: np.ndarray, W: np.ndarray, b: np.ndarray):
    y = x @ W + b
    return y, x


def head_backward(pred: np.ndarray, target: np.ndarray, x: np.ndarray,
                  W: np.ndarray):
    """0.5*mse 反向。返回 (grad_input, grad_W, grad_b)。"""
    n = pred.shape[0]
    grad_pred = (pred - target) / n
    grad_x = grad_pred @ W.T
    grad_W = x.T @ grad_pred
    grad_b = grad_pred.sum(axis=0)
    return grad_x, grad_W, grad_b


def sgd_update(params, grads, lr: float):
    for (W, b), (gW, gb) in zip(params, grads):
        W -= lr * gW
        b -= lr * gb


# ----------------------------------------------------------------------
# 版本化参数表
# ----------------------------------------------------------------------

@dataclass
class ParamVersion:
    version: int
    digest: str
    params: list  # [(W, b), ...] 不可变快照（语义上不可变；REF 危害演示除外）


class ParamStore:
    """前端参数的不可变版本仓库（协调者持有）。"""

    def __init__(self, initial_params):
        v0 = [ (W.copy(), b.copy()) for W, b in initial_params ]
        self._versions: dict[int, ParamVersion] = {}
        self._put(0, v0)
        self.latest = 0

    def _put(self, version: int, params):
        digest = hashlib.sha256()
        for W, b in params:
            digest.update(fingerprint(W).encode())
            digest.update(fingerprint(b).encode())
        self._versions[version] = ParamVersion(version, digest.hexdigest(), params)

    def get(self, version: int) -> ParamVersion:
        return self._versions[version]

    def stage_digest(self, version: int, stage: int) -> str:
        """某版本下某一级参数的内容摘要（参与版本键）。"""
        pv = self._versions[version]
        W, b = pv.params[stage]
        h = hashlib.sha256()
        h.update(fingerprint(W).encode())
        h.update(fingerprint(b).encode())
        return h.hexdigest()

    def append_version(self, params) -> int:
        self.latest += 1
        self._put(self.latest, [ (W.copy(), b.copy()) for W, b in params ])
        return self.latest

    def sweep(self, referenced_digests: set[str]) -> list[int]:
        """回收没有任何缓存条目引用的旧参数版本（v0 与最新版本永不回收）。"""
        removed = []
        for v in list(self._versions):
            if v == 0 or v == self.latest:
                continue
            if self._versions[v].digest not in referenced_digests:
                del self._versions[v]
                removed.append(v)
        return removed

    def all_frontend_weights(self, version: int):
        pv = self._versions[version]
        out = []
        for W, b in pv.params:
            out.extend([W, b])
        return out
