"""本地流水线训练实验：共享冻结前端 + 版本化激活缓存。"""

from .keys import VersionKey
from .cache import ActivationCache, Mode, EntryState, Lease, CacheCorruptionError
from .model import ParamStore, stage_forward, stage_backgrad, stage_param_grads, head_forward, head_backward, sgd_update
from .pipeline import Pipeline, Task, RunResult
from .factory import build_experiment, CONFIG_DIGEST

__all__ = [
    "VersionKey",
    "ActivationCache",
    "Mode",
    "EntryState",
    "Lease",
    "CacheCorruptionError",
    "ParamStore",
    "stage_forward",
    "stage_backgrad",
    "stage_param_grads",
    "head_forward",
    "head_backward",
    "sgd_update",
    "Pipeline",
    "Task",
    "RunResult",
    "build_experiment",
    "CONFIG_DIGEST",
]
