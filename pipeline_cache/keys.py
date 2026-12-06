"""缓存版本键定义。

复用条件（题目要求：只有输入和前端参数完全一致时才复用）：

    key = (stage, input_digest, param_digest, config_digest)

* input_digest  —— 该阶段输入激活的内容摘要；stage 0 为原始批次摘要，
                   之后每一级取上一级输出摘要，形成链式绑定，上游任何
                   变化都会让下游所有键失效。
* param_digest  —— 该阶段前端参数快照的内容摘要；任务 A 解冻并更新前端
                   后产生新版本，其键与任务 B 仍在使用的旧版本键互不相同。
* config_digest —— 模型结构/算子版本摘要，结构升级时旧缓存整体失效。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class VersionKey:
    stage: int
    input_digest: str
    param_digest: str
    config_digest: str

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(str(self.stage).encode())
        h.update(b"|")
        h.update(self.input_digest.encode())
        h.update(b"|")
        h.update(self.param_digest.encode())
        h.update(b"|")
        h.update(self.config_digest.encode())
        return h.hexdigest()

    def short(self) -> str:
        return self.digest()[:10]
