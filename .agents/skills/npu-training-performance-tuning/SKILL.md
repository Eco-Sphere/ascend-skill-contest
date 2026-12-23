---
name: npu-training-performance-tuning
description: NPU（昇腾）模型训练性能优化通用技能：训练已跑通之后的提速与调优闭环。先建基线（稳态 s/it、显存峰值、精度、MFU 等级），再用 torch_npu.profiler / msprof / MindStudio Insight 采集，按 step 时间分解（迭代间隙/计算/拖尾/Free）归因到数据、计算、通信、下发、显存五维度，逐维度套用手段矩阵（环境变量、绑核、taskqueue、融合算子、亲和优化器、CPU 回退消除、算子二进制、通算重叠、HCCL 调优、并行策略、DataLoader、batch/AMP/重计算/Swap/ZeRO 阶梯），每项改动带收益验证与精度回归。当用户提到：训练性能优化、性能调优、训练慢、提速、加速、吞吐提升、s/it 高、训练耗时、MFU 低、算力利用率低、free 占比高、host bound、算子下发慢、拖尾、迭代间隙、通信耗时、AllReduce 慢、快慢卡、显存占满、OOM、profiling、profile、msprof、MindStudio Insight、TASK_QUEUE、绑核、融合算子、亲和优化器、HCCL、通算重叠、重计算、显存优化、数据加载慢 等场景时使用。
---

# 模型训练性能优化通用手册（NPU/昇腾为主，方法论通用）

一句话：**训练已跑通，要跑得更快**——先测量、再归因、后优化、必回归。

资料来源：昇腾社区《PyTorch 训练模型迁移调优指南·性能调优》、TorchNPU/MindSpeed/MindStudio/HCCL 官方文档、Hermes 论文（USENIX ATC'25）、verl/vLLM-Ascend/LLaMA-Factory/ModelArts 昇腾调优实战（原始链接见 `reference/npu_tuning_reference.md` §9）。

## 适用边界（先对准需求）

- **适用**：训练已跑通，需要提速、提吞吐、降显存的一切场景（CV / LLM / MoE / RL 各任务类型）。
- **不适用**：
  - 训练尚未跑通（报错修复、设备迁移适配是前置工作，先完成再谈性能）；
  - 需要的是收敛精度调优（模型结构、损失、超参搜索改变的是结果质量，不属于性能优化）；
  - 推理性能优化（本技能聚焦训练侧，但 step 时间分解方法论同样适用）。

## 硬性原则（违反即返工）

1. **无基线不开工**：稳态 s/it、显存峰值、精度主指标三件套记录在案，否则"提升"无从谈起。
2. **一次只改一个变量**：改动前后同条件（同 batch/seed/数据/卡数）复测，收益可归因；说不清收益的改动一律回退。
3. **不改模型功能**：优化不得改变数学语义（结构/损失/优化器语义/超参含义）。确需替换（融合算子、等价数学展开）时：设备分支保留原路径 + 同 seed 若干 step 数值对齐（loss allclose，fp16 下 rtol ~1e-3 量级）。
4. **稳态测量**：跳过第 1 个 epoch（算子编译 + 数据增强预热），取最后 1–2 个 epoch；吞吐 = 全局 batch ÷ 单步秒数。
5. **环境变量逐项实测**：只保留实测有效的项，勿堆未验证变量；已知冲突项不得并存（见冲突表）。
6. **性能/精度/显存三角**：重计算、Swap、offload、通信压缩都有代价，取舍显式告知用户，不由助手默认拍板。

## 优化总流程（五阶段，上一阶段出口判据不齐不进下一阶段）

| 阶段 | 内容 | 出口判据 |
| --- | --- | --- |
| 0 基线 | 稳态吞吐、显存、精度、MFU 等级 | 基线四件套记录在案 |
| 1 采集 | profiler 采集（工具矩阵选一） | trace + op/hccl summary 到手 |
| 2 定位 | step 时间分解 → 五维度归因 | 瓶颈维度 + 证据链明确 |
| 3 优化 | 按维度手段矩阵逐项实施 | 每项有前后对照数据 |
| 4 验证 | 收益合并复测 + 精度回归 | 收益表 + 精度无损 + 改动固化 |

### 阶段 0：基线（没有对照就没有优化）

| 项 | 测法 |
| --- | --- |
| 稳态 s/it | 训练日志最后 1–2 个 epoch（勿用第 1 epoch、勿用 profiler 采集期数据） |
| 显存峰值 | 稳态时 `npu-smi info` 查看（目标 ~90%，见显存维度） |
| 精度主指标 | 收敛终值（防"提速但训崩"） |
| MFU 等级 | 按通用口径估算：6 × 参数量 × 每步 tokens ÷（峰值算力 × step 时长 × 卡数）。≥40% 优秀 / 30–40% 良好 / 20–30% 一般 / <20% 需优化（MoE 用激活参数量） |
| 环境快照 | 卡型号/卡数、torch/torch_npu/CANN 版本、并行策略、batch/AMP 精度 |

### 阶段 1：采集（工具矩阵）

| 工具 | 用法 | 适用 |
| --- | --- | --- |
| `torch_npu.profiler` | 代码内嵌（模板 `scripts/profile_patch.py`） | 首选，粒度可控 |
| `msprof --application="python3 train.py" --output=...` | 命令行包裹 | 不想改代码 |
| `msprof-analyze advisor all -d <prof目录>` | 对采集结果自动给专家建议 | 快速体检 |
| MindStudio Insight | 导入 PROF_* 目录可视化 | 深入分析 Timeline/通信/Host Bound |

采集要点：schedule 设 `skip_first` 跳过编译预热；active 只采 1–2 个 step（防磁盘写满）；多卡默认只对 1 个 rank 采集（对比快慢卡时才多 rank）；同一进程不要混用多种采集方式。

### 阶段 2：定位（时间去哪了）

**step 时间四分解**（Timeline / Step Trace 通用口径）：

| 分解段 | 含义 | 占比高 → 指向 |
| --- | --- | --- |
| 迭代间隙 gap | 前向开始前等数据（理想 <1ms） | **数据**维度 |
| 前反向计算 | NPU kernel busy | **计算**维度 |
| 拖尾 tail | 参数更新 + 集合通信 | **通信** / 优化器 |
| Free（计算中穿插的设备空闲） | Host 来不及下发 | **下发**维度 |
| OOM / batch 上不去 | — | **显存**维度 |

**五维度归因速查**（症状详表见 `reference/bottleneck_matrix.md`）：

| 观测证据 | 归因 | 首要手段（reference 章节） |
| --- | --- | --- |
| NPU 利用率低 + `top` 见 python 进程单核打满 | Host bound：下发慢 / CPU 回退算子 | 环境变量免费项 → 回退消除 → 小算子融合（§1/§2/§3） |
| Dequeue 有间隙（等数据） | 数据管线供不上 | DataLoader 参数 → 二进制缓存 → 每卡读取（§5） |
| 通信耗时占比高 / Overlap Analysis 显示未掩盖 | 通信 | 通算重叠 → HCCL 变量 → 并行策略（§4） |
| NPU busy 但吞吐仍低 | 计算本身慢 | 融合算子 → 亲和优化器 → 格式/连续性（§3） |
| 显存限制 batch 上不去 | 显存 | batch→AMP→内存池→重计算→Swap→ZeRO 阶梯（§6） |

多维度并存时的实施顺序：**先收割免费项**（环境变量/绑核，一次试完，成本低）→ **再按瓶颈占比从大到小逐项攻坚** → 结构级改动（并行策略/重计算/ZeRO）放最后。

### 阶段 3：手段矩阵（概览；细节、参数与实测数字见 `reference/npu_tuning_reference.md`）

**§1 环境变量（免费项，每轮开工先过一遍）**：`TASK_QUEUE_ENABLE=2`（下发流水，host bound 实测吞吐 +10%）/ `CPU_AFFINITY_CONF=2`（细粒度绑核）/ CPU 高性能模式 / `HCCL_CONNECT_TIMEOUT=7200`（建链慢机器防超时）。

**§2 下发（Host）**：taskqueue 三级原理与约束 / 绑核与 NUMA / 小算子融合（device 快 host 慢 → device 空等）/ CPU 回退算子消除（等价数学展开，`torch.linalg.det` 2×2 案例）/ 动态 shape → 算子二进制（`set_compile_mode(jit_compile=False)`，实测 step 1.4s→1.2s）/ torch.compile、ACL Graph、shape 分档。

**§3 计算**：融合算子表（FusionAttention / RotaryMul / RmsNorm / SwiGLU / GroupMatMul / MC2；MindSpeed 开关、LLaMA-Factory `use_v1_kernels`、`flash_attn: fa2`）/ NPU 亲和优化器（`torch_npu.optim.NpuFused*`，AMP 下收益最大）/ 格式转换与连续性 / MoE 专项（nonzero 同步消除、专家权重 stack、dispatcher 通算重叠、EPLB 负载均衡）。

**§4 通信**：通算重叠（DDP 分桶、梯度分块；VGG16 实测 76.5→56.6ms/step）/ HCCL 变量（`HCCL_OP_EXPANSION_MODE=AIV` 实测 +7%、`HCCL_INTRA_ROCE_ENABLE`、`HCCL_RDMA_TC/SL`、`HCCL_BUFFSIZE`）/ 并行策略选择（通信开销 pp<dp<ep<cp<tp 递增）/ 快慢卡与负载均衡。

**§5 数据**：`num_workers` / `pin_memory` / `persistent_workers` / prefetcher / 预转二进制（压缩格式解码加重 host bound）/ NVMe 与 NUMA / 每卡读取（0 卡读 + 广播是性能杀手）。

**§6 显存→吞吐**：batch 逐档上调至显存 90–95% 后回退一档 / AMP（fp16+GradScaler 或 bf16）/ 内存池（`PYTORCH_NPU_ALLOC_CONF`：`expandable_segments` 实测省 5G、`max_split_size_mb` 实测每步省 0.5–1G）/ 重计算阶梯（select→full→通信重计算）/ Swap（layer/op 级，PCIe 换显存）/ ZeRO-FSDP（Zero2/Zero3/HSDP）与分布式优化器 / PP 层数手工均衡。

### 阶段 4：验证与固化

1. **单项收益表**：每项改动记 `改动 | 前 s/it | 后 s/it | 净提升 | 代价`；
2. **合并复测**：保留项合并跑一轮——部分优化互斥或挤占同一资源（显存/带宽），合并收益 ≠ 单项之和，以合并实测为准；
3. **精度回归**：同 seed 若干 step loss 对齐（fp16 rtol ~1e-3）→ 完整收敛主指标对比（相对差 ≤1% 视为无损）；
4. **固化交付**：环境变量进启动脚本（模板 `scripts/env_perf_npu.sh`）+ 代码改动 git patch 归档 + 踩坑记 FAQ。

## 已知冲突与坑（勿踩）

| 冲突/坑 | 说明 |
| --- | --- |
| ACL Graph × `TASK_QUEUE_ENABLE=2` | 原理冲突，二者不能同时开启（要图模式就退回 L1） |
| `ASCEND_LAUNCH_BLOCKING=1` × taskqueue | 调试用同步变量，开启即关闭 taskqueue，性能验证前记得清掉 |
| `TASK_QUEUE_ENABLE=2` × 显存紧张 | workspace 迁独立内存池，峰值可能上涨；内存紧张先用 L1 |
| taskqueue × 多线程多流跨流依赖 | 依赖倒置会队头阻塞死锁，需保证多线程下发顺序 |
| 绑核 × 容器 cgroup 限制 | 冲突检测误判导致绑核静默失效，加 `force:1` 跳过检测 |
| 共卡训推（RL 框架训练推理同进程） | HCCL_BUFFERSIZE / ALLOC_CONF / taskqueue / 绑核 / 内存回收互相干扰，逐项实测再定 |
| profiler 数据当基线 | 采集本身有开销，基线与收益对比都用非采集稳态日志 |
| NpuFused 变体混用 | apex 与 torch_npu 的 NpuFused* 实现有差异，与基线保持同源；切换须重跑精度 |
| 首 epoch 慢 | 算子编译 + 数据增强预热，正常现象，勿当瓶颈处理 |
| 逐项收益无法叠加 | 通算重叠与融合算子可能争同一块 HBM 带宽，合并后须整体复测 |

## 报告格式（每轮优化向用户汇报）

1. **基线**：环境快照 + 四件套数值；
2. **瓶颈归因**：step 时间分解占比 + 证据（trace 片段 / CSV 行 / npu-smi 截图）；
3. **已实施项**：单项收益表（改动/前后 s/it/净提升/代价）；
4. **合并结果**：合并后吞吐、显存、精度 vs 基线；
5. **未做项与理由**：剩余手段、预期收益（对照 `reference/npu_tuning_reference.md` §8 案例库）、所需资源/权限。

## 文件导航

| 文件 | 内容 |
| --- | --- |
| `reference/npu_tuning_reference.md` | 六维度手段详解：参数表、原理、约束、实测收益案例库、来源清单 |
| `reference/bottleneck_matrix.md` | 症状 → 诊断 → 手段速查矩阵（含排查命令） |
| `scripts/profile_patch.py` | torch_npu.profiler 采集补丁模板（复制即用） |
| `scripts/env_perf_npu.sh` | 性能环境变量模板（逐项注释约束与实测收益） |
