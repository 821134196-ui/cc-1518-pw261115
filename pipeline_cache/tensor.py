"""张量内容指纹工具。

全程使用 float64 + 确定性生成器，同一逻辑张量在不同进程里重算必须得到
逐字节一致的结果，因此直接对 ndarray 的原始字节做 sha256。
"""

from __future__ import annotations

import hashlib

import numpy as np


def fingerprint(arr: np.ndarray) -> str:
    """计算 ndarray 的内容摘要（形状、dtype、原始字节均参与）。"""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(repr(a.shape).encode("utf-8"))
    h.update(b"|")
    h.update(str(a.dtype).encode("utf-8"))
    h.update(b"|")
    h.update(a.tobytes())
    return h.hexdigest()


def weights_fingerprint(arrays) -> str:
    """按固定顺序对一组权重数组求联合摘要，用于逐步权重核对。"""
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(repr(a.shape).encode("utf-8"))
        h.update(b"|")
        h.update(str(a.dtype).encode("utf-8"))
        h.update(b"|")
        h.update(a.tobytes())
        h.update(b"#")
    return h.hexdigest()
