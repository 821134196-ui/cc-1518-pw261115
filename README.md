# 本地流水线训练实验：共享冻结前端 + 版本化激活缓存

两条训练任务（A/B）共享同一段三级冻结前端。只有 **输入与前端参数版本
完全一致** 时才复用缓存的中间激活；任务 A 在第 1 步后解冻前端并推进
参数版本，任务 B 继续使用旧版本缓存；另含真实多进程的 worker 丢失与
重算恢复演示。

## 目录结构

```
pipeline_cache/
  tensor.py        张量内容指纹（sha256，float64 确定性）
  keys.py          版本键 VersionKey
  cache.py         ActivationCache：三态条目、租约、LRU、恢复语义、三种保留模式
  model.py         确定性 MLP、前向/反向、版本化参数表 ParamStore
  pipeline.py      两任务阶段级交替调度的训练流水线
  ground_truth.py  独立基准真相：不经缓存、全程重算
  factory.py       实验构造
  verify.py        三模式逐步核对 + 引用篡改危害对照
  experiments.py   入口 1：三模式对照实验报告
  crash_demo.py    入口 2：真实子进程丢失/恢复/重算演示
tests/             18 个单元测试（缓存语义 + 端到端核对）
```

## 一、共享缓存语义（题目要求的正式规定）

### 1. 版本键

```
VersionKey(stage, input_digest, param_digest, config_digest)
```

- `input_digest`：该阶段输入激活的 sha256。stage 0 绑定原始批次，
  之后逐级取上一级输出摘要，形成链式（Merkle 式）绑定，上游任何
  变化都会让下游所有键失效；
- `param_digest`：该级前端参数快照的内容摘要。A 解冻产生 v1/v2，
  B 仍在 v0 —— 同一 stage 因参数摘要不同而键不同，结果安全共存；
- `config_digest`：模型结构/算子配置摘要，结构升级后旧键整体失效。
- **复用条件：四元组完全相等。输入不同或参数版本不同都不会命中。**

### 2. 借用 / 释放（租约）

- 条目三态：`EMPTY → COMPUTING → READY`；
- `acquire` 命中 READY：`refcount += 1` 并返回借用租约；未命中则
  建立 COMPUTING 条目并返回计算租约，计算完成后 `commit` 转 READY；
- 同键并发计算：后来者拿到 **等待租约（is_waiter）**，不持有引用、
  不可提交，稍后重新 acquire 即可；
- `release` 归还借用，幂等；`refcount > 0` 的条目 **禁止 LRU 淘汰**
  （另一条任务仍在用的旧版本因此受保护）；
- LRU 只在 `refcount == 0` 的 READY 条目间按最久未用顺序淘汰；
  容量不足且全部被借用时抛 `CapacityError`，而不是破坏借用。

### 3. 进程丢失与恢复语义

缓存与参数版本表常驻协调者进程，worker 无状态。`recover_worker(wid)`：

1. 该 worker 名下租约全部回收（等待租约直接注销，持有租约减引用）；
2. 它正在计算的 `COMPUTING` 条目重置为 `EMPTY`，等待 **幂等重算**
   （计入 `n_crash_recomputes`）；
3. `READY` 条目一律保留，新 worker 重新 acquire 直接命中、不重算；
4. 新 worker 启动时先重新同步当前参数版本再服务；
5. 重算提交时重新摘要并校验：键字段不符、或重算结果与该键历史结果
   不一致，一律抛 `CacheCorruptionError` —— 保证同版本键下重算结果
   逐字节复现。

### 4. 三种保留模式对照

| 模式 | 语义 | 原地篡改 | 容量 |
|---|---|---|---|
| `copy` | 早拷贝：提交与借用都复制数组 | 只改借用方副本，缓存不受影响 | 有限，LRU |
| `ref` | 按引用保留：零拷贝 | 直接改到缓存本体，命中校验/重算时抛 `CacheCorruptionError` | 有限，LRU |
| `eternal` | 跑完不断开：只增不删 | 作为逐步核对的基准真相 | 无限 |

## 二、逐步核对方法

- `ground_truth.py` 完全绕过缓存，两条任务各自顺序重算每一级激活；
- 每个 `(任务, 步, 级)` 的激活 sha256、每步结束的前端版本摘要与
  head 摘要、最终完整权重 sha256，三种模式与基准真相两两比对；
- 另核对缓存行为事实：同输入同参数的跨任务命中、解冻后 A 全部未
  命中、B 始终停在 v0、有限容量模式发生 LRU 而 eternal 零淘汰。

## 三、运行

```bash
pip install numpy
python3 -m unittest discover -s tests -v   # 18 个测试
python3 -m pipeline_cache.experiments      # 三模式对照 + 逐步核对
python3 -m pipeline_cache.crash_demo       # 真实子进程丢失恢复演示
bash run_all.sh                            # 一键全跑
```

## 四、预期现象（4 个训练步，容量 12）

- 第 1 步两条任务输入完全相同：A 三级全部 miss，B 三级全部 **hit**，
  命中的版本键与激活摘要逐字节相同；
- 第 2 步 A 仍按 v0 计算，该步结束后解冻生成 v1；B 全程 v0；
- 第 3 步 A 按 v1 全部 miss，B 继续 v0；第 4 步 A 推进到 v2；
- copy/ref：21 次提交、3 次命中、9 次 LRU 淘汰；eternal：0 淘汰、
  21 条目全部保留；
- 三模式最终前端权重与两个 head 的 sha256 完全相同，且等于独立
  基准真相；
- 篡改对照：ref 模式立即报 `CacheCorruptionError`，copy 模式缓存无损；
- 崩溃演示：计算中被杀 → EMPTY → 重启 worker 重算且摘要一致；
  持借用被杀 → READY 保留、租约回收、新 worker 直接命中。
