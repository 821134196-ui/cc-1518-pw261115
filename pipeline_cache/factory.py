"""实验构造工厂与统一配置摘要。"""

from __future__ import annotations

from .cache import ActivationCache, Mode
from .model import config_digest
from .pipeline import Pipeline

CONFIG_DIGEST = config_digest()


def build_experiment(mode: Mode, capacity: int | None = None,
                     lr: float = 0.05) -> Pipeline:
    """构造一条指定缓存模式的流水线。

    COPY/REF 使用有限容量以演示借用保护下的 LRU；
    ETERNAL 不限容量、跑完不断开，作为基准真相。
    """
    if mode is Mode.ETERNAL:
        cache = ActivationCache(mode, capacity=None)
    else:
        cache = ActivationCache(mode, capacity=capacity if capacity is not None else 12)
    return Pipeline(cache, lr=lr, cfg_digest=CONFIG_DIGEST)
