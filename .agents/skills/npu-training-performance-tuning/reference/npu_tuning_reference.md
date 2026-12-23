# NPU 训练性能调优参考手册

配套 SKILL.md 的深度参考：六维度手段的原理、配置方法、约束与实测收益。每条尽量标注出处（§9 来源清单）。

## §1 环境变量速查（免费项，开工先过一遍）

| 变量 | 值 | 作用 | 约束 / 坑 |
| --- | --- | --- | --- |
| `TASK_QUEUE_ENABLE` | 2 | 算子下发二级流水：L2 在 L1 基础上把 workspace 任务迁至二级流水，掩盖效果更好（典型下发延迟降 5–20%；DAPO RL 实测吞吐 +10%） | 默认 1；L2 仅二进制算子场景生效；可能推高显存峰值；与 ACL Graph 冲突；`ASCEND_LAUNCH_BLOCKING=1` 使其失效；多线程多流跨流依赖有死锁风险 |
| `CPU_AFFINITY_CONF` | 2 | 细粒度绑核：热点线程（主线程/二级流水线程）锚定固定 CPU 核，避免跨 NUMA 访存与线程抢占。官方推荐细粒度（2）优于粗粒度（1） | 容器 cgroup 隔离误判时加 `force:1`；部分业务线程抢占反而劣化，须实测；Docker 可能改变 device↔NUMA 映射 |
| `HCCL_CONNECT_TIMEOUT` | 7200 | 集合通信建链超时放宽 | 非提速项，防首轮建链慢的机器超时 |
| `HCCL_OP_EXPANSION_MODE` | AIV | 通信算法编排从 AI_CPU 下沉到 Vector Core 执行 | Qwen3-30B 实测 +7%；取值 AI_CPU/AIV/HOST/HOST_TS |
| `HCCL_INTRA_ROCE_ENABLE` | 1 | Server 内 mesh 间（如 Box16 两个 8P 组）用 RDMA 替代 SDMA 链路 | 虚拟化场景或 PCIe 带宽 <20GB/s 时开；与 `HCCL_INTRA_PCIE_ENABLE` 不能同时为 1 |
| `HCCL_RDMA_TC` | 按网络 | RDMA 网卡流量类别 | [0,255] 且为 4 的倍数，默认 132；网卡与交换机 QoS 不匹配导致带宽下降时配 |
| `HCCL_RDMA_SL` | 与 PFC 一致 | RDMA 服务级别 | [0,7] 默认 4；必须与网卡 PFC 优先级一致，不一致性能劣化 |
| `HCCL_BUFFSIZE` | 按梯度量 | 通信缓冲区大小（MB），过大消息自动分片 | 社区经验：单卡梯度总量的 1.2–1.5 倍；过大占显存 |
| `PYTORCH_NPU_ALLOC_CONF` | 见 §6.3 | 内存池 / 虚拟内存 / 碎片控制 | 见 §6.3 |
| `LD_PRELOAD=libjemalloc.so` | — | 替换默认内存分配器，host bound 场景 Qwen3-30B 实测 +7% | 与内存池类优化同场竞态，逐项实测 |

原则：**逐项实测有效才保留**（每项都要有前后对照数据），模板见 `scripts/env_perf_npu.sh`。社区流传但未入官方文档的 HCCL 变量（`HCCL_ALGO`、`HCCL_CHUNK_SIZE`、`HCCL_ENABLE_MSG_MERGE` 等）用前先查所用 CANN 版本《HCCL 集合通信库用户指南》确认。

## §2 下发（Host）维度——昇腾最常见的隐藏瓶颈

### 2.1 为什么会 host bound

算子在 NPU 上执行很快（尤其小算子串），Host 侧 CPU 来不及完成算子准备与下发，Device 空等——timeline 表现为 **Free 占比高 / Dequeue 有间隙**。官方 profiling 指南对 Dequeue 间隙的建议路径：**增加 batch size → 绑核 & 高性能模式 → NPU 亲和优化器 → 自定义融合算子**。

### 2.2 taskqueue 三级

| 级别 | 行为 |
| --- | --- |
| 0 | 关闭流水优化，经典串行下发（调试用） |
| 1（默认） | aclnn Host API 调用迁移到二级流水线程，一二级流水经队列传递并行 |
| 2 | 再把 workspace 计算与申请下放（独立内存池 → 可能涨显存峰值），仅二进制算子场景生效 |

适用：Host 下发对耗时敏感、算子密集单算子耗时短（大模型逐 element-wise 算子）、需降 CPU 指令缓存缺失率。

### 2.3 绑核

- 格式：`CPU_AFFINITY_CONF=<mode>,force:<v>,npu<n>:<a>-<b>,npu_affine:<v>`；
- 默认绑核区间 = CPU 总核数 ÷ NPU 卡数 均分（160 核 8 卡 → 卡 0 占 [0,19]）；
- `lscpu` 查 NUMA 拓扑；虚拟机/容器可能改变映射，按实际映射自定义区间；
- 适用：Host 下发慢、卡间业务耗时波动大。

### 2.4 CPU 高性能模式

Host bound 时把 CPU governor 切 performance（绑核 & 高性能模式是官方建议的 Dequeue 间隙对策之一）。

### 2.5 小算子融合（下发瓶颈的算子级解法）

小算子在 device 上太快、下发成瓶颈 → 融合成单算子。官方对照表：

| 小算子串 | 融合算子 |
| --- | --- |
| transpose + matmul | `matmul_transpose()` / `MatmulApply()` |
| add + softmax + dropout | `fuse_add_softmax_dropout()` |
| transpose + reshape | `torch.npu_confusion_transpose()` |
| sigmoid + mul | `npu_silu()` / `SiLU()` |

### 2.6 CPU 回退算子消除

- **症状**：吞吐显著低于预期量级、`top` 中 python 进程单核打满、NPU 利用率上不去；NPU Profiler / AscendCL 告警可定位到具体算子。
- **实战案例**：`torch.linalg.det`（`aten::_linalg_det`）对 2×2 矩阵每 step 走 CPU 回退 → 手写行列式展开（ad−bc），数值语义不变，回退彻底消除。
- **修法原则**：优先**等价数学展开**（手写公式、换等价算子组合）；替换前后跑若干 step 对比 loss 数值一致性；改动说明中写明依据。
- **排查时机**：功能打通后、调 batch 之前——先消回退，batch 调优数据才有意义。

### 2.7 动态 shape 与算子二进制

- 固定 shape 的收益原理：编译期确定 tensor 大小 → 存储利用率高、可做针对性优化、无 Scalar 实时计算、指令参数为常量不插入额外同步。
- 动态 shape 场景每次调用算子都带编译开销 → 安装**算子二进制包** + 关闭在线编译：

```python
if __name__ == '__main__':
    torch_npu.npu.set_compile_mode(jit_compile=False)
    main()
```

实测：step 1.4s → 1.2s（华为云调优案例）。

- torch.compile 侧：`dynamic=None`（自动动态）/ `True`（符号化）/ `False`（静态）；shape_handling 分档可把 4 次编译降到 2 次。

### 2.8 图模式：torch.compile / ACL Graph

- `enforce_eager=False` 启用 ACL Graph（类 CUDA Graph，消除 Python/下发开销）；
- **ACL Graph 与 `TASK_QUEUE_ENABLE=2` 原理冲突，不能同时开启**。

### 2.9 jemalloc

`LD_PRELOAD` 注入 jemalloc 替代默认分配器，host bound 场景 Qwen3-30B 异步训练实测训练时间 −7%。

## §3 计算维度

### 3.1 融合算子（数学等价替换，减少冗余计算与下发次数）

torch_npu 原生 API（签名随版本变化，接入前查所用版本文档）：

| 算子 | 融合的计算 | 要点 |
| --- | --- | --- |
| `torch_npu.npu_fusion_attention` | QK^T·scale + mask + softmax + dropout + PV（FlashAttention 语义） | 先试 `F.scaled_dot_product_attention`（新版部分场景自动融合），手写展开的 attention 才需显式替换 |
| `torch_npu.npu_rotary_mul(x, r1, r2)` | RoPE 旋转位置编码 | x/r1/r2 均为 4 维 Tensor |
| `torch_npu.npu_rms_norm(self, gamma, epsilon)` | RMSNorm + 缩放 | 返回 `(y, rstd)`，rstd 供反向 |
| `torch_npu.npu_swiglu(self, dim=-1)` | GLU 类 FFN（gate·act·up） | shape 支持 1–8 维 |
| `torch_npu.npu_grouped_matmul(x, weight, ...)` | MoE 分组矩阵乘 | `group_list`/`split_item`/`group_type` 等参数见文档 |
| MC2 系列计算通信融合 | matmul 与 allreduce 融合、切分流水 | verl Megatron 开关 `use_ascend_mc2=True`；实测单步 −6.7% |

MindSpeed/Megatron 开关（verl 口径）：`use_flash_attn=True`、`apply_rope_fusion` + `use_fused_rotary_pos_emb`、`use_fused_rmsnorm`、`moe_grouped_gemm`、`use_fused_swiglu`、`use_fused_moe_token_permute_and_unpermute`、`use_ascend_mc2`、`sequence_parallel`、`context_parallel_size`。

LLaMA-Factory：`use_v1_kernels: true`（自动替换 NpuFusedRMSNorm/SwiGlu/RoPE/MoE）+ `flash_attn: fa2`。

**接入三原则**（守住"不改功能"）：

1. **热点驱动**：先 profile 定位，一次只替换一个模块，前后各测一次 s/it 归因收益；
2. **设备分支**：融合路径放 `torch.npu.is_available()` 分支内，GPU/原路径原样保留；
3. **数值对齐**：同 seed 跑若干 step，loss 与关键输出张量 allclose（fp16 rtol ~1e-3）才保留；核对 AMP dtype 约定与 autocast 是否冲突。

### 3.2 NPU 亲和优化器

AMP 下每次参数更新（loss 乘/除缩放系数 + add/mul/sqrt 连续小算子）下发成瓶颈 → 换融合优化器，多个小算子融合后一次下发。

| 原优化器 | NPU 亲和版 |
| --- | --- |
| `torch.optim.SGD` | `torch_npu.optim.NpuFusedSGD` |
| `torch.optim.Adam` / `AdamW` / `AdamP` | `NpuFusedAdam` / `NpuFusedAdamW` / `NpuFusedAdamP` |
| `torch.optim.Adadelta` / `RMSprop` | `NpuFusedAdadelta` / `NpuFusedRMSprop` |
| `torch.optim.Lamb` / BertAdam / RMSpropTF | `NpuFusedLamb` / `NpuFusedBertAdam` / `NpuFusedRMSpropTF` |

注意：apex 与 torch_npu 两个来源的 NpuFused* 实现有差异，与基线保持同源，切换须重验精度（有模型换用后精度异常的先例）。

### 3.3 格式转换与连续性

- profiler 发现 transdata / 格式转换类算子耗时占比高时处理：让输入布局匹配算子偏好（ND/NZ）；
- 非连续 Tensor 先显式 `contiguous()` 再入算子，避免算子内部隐式转换多次发生；
- 实测例：Qwen3-30B 关闭 GMM 的 NZ 转换（权重加载需 128×3×48 次 ND-NZ 转换）推理 +1%。

### 3.4 MoE 专项

| 问题 | 手段 | 实测 |
| --- | --- | --- |
| `nonzero`/动态索引输出 shape 不定 → host-device 同步，free 高达 61% | 改写避免动态 shape（如合并乘法、grouped matmul 融合） | 训练时间减半 |
| 专家权重分散存储，transpose 27% + stack 14% 耗时 | 预处理将全部专家权重提前 `stack` 合并（参考 VeOmni 权重合并脚本） | 训练时间 −15% |
| `row_idx` 重复计算（arange + transpose） | `npu_moe_gating_top_k_softmax` 输出 row_idx 直接透传给 `fused_experts` | 推理 −2% |
| EP 通信未隐藏 | dispatcher 通算重叠：`--moe-alltoall-overlap-comm`、`--moe-fb-overlap`、`--moe-allgather-overlap-comm` + `--moe-permutation-async-comm` | MoE alltoall 分支优化 10%+ |
| 动态内存大、内存墙 | `--moe-zero-memory level0`（重通信 + 细粒度重计算 + 针对性 swap） | +10%（叠 shared-expert-overlap 后仍 +4%） |
| 专家切分策略 | ep≤16 用 all2all，ep>16 用 all2allv；专家过小用 ETP 避免切太碎 | EP2 与 EP8 差 2 倍 |
| 专家负载不均 | EPLB（冗余专家 + 分层均衡），MindStudio Insight 热力图定位冷热专家 | — |
| 大规模 EP | Qwen3-235B EP128（128 专家）| 端到端 2.0×+（业界设备口径） |

### 3.5 重计算的性能代价

重计算用算力换显存，是性能负项：

- 显存富余时优先关掉或缩小范围；Megatron `recompute-method=block`（前 N 层重算）在显存有余时优于 `uniform`（均分）；
- MindSpeed PP 手工层数均衡（`--use-manual-layer-allocation` + `--manual-layers`）：解决 PP 显存头重脚轻，免重计算——BLOOM-176B 96 卡峰值内存 −11.9%，带来 40% 性能提升。

## §4 通信维度

### 4.1 通算重叠

原理：异步通信 + 计算流/通信流分离 + 梯度分块流水，把 `Tc + Tcomm` 压到 `max(Tc, Tcomm)`。

| 手段 | 说明 |
| --- | --- |
| DDP 分桶 | `bucket_cap_mb` 调大减少通信次数；`gradient_as_bucket_view=True` 省一次拷贝；`find_unused_parameters=False`（无未用参数时） |
| 梯度分段同步 | 反向算完一段立刻启动该段 AllReduce，与剩余梯度计算重叠（如 ResNet50 160 个权重切 [85,160] 两段） |
| overlap 开关 | Megatron/MindSpeed 各类 `--*-overlap-comm`、verl `use_ascend_mc2` |
| 通信算子换掉 | 小包/多次握手 → 梯度融合（多次小 AllReduce 合并） |

实测锚点：VGG16 梯度融合——计算 54.6→52.9ms、非重叠通信 21.8→3.6ms、单步 76.5→56.6ms。

### 4.2 HCCL 要点

- **链路**：Server 内 HCCS（快）自动优先；跨 Server 走 RoCE。Server 内/间算法（Mesh/Ring/Double-Ring/RHD/Pipeline 等）自适应选择，默认无须配置；
- **变量**：见 §1 表（`HCCL_OP_EXPANSION_MODE=AIV` / `HCCL_INTRA_ROCE_ENABLE` / `HCCL_RDMA_TC` / `HCCL_RDMA_SL` / `HCCL_BUFFSIZE`）；
- **排查视图**：`hccl_statistic_*.csv`（通信算子统计）+ `msprof_*.json` 的 HCCL 层级与 **Overlap Analysis**（通算掩盖分析）；只有多卡/多机场景才有数据；
- **带宽争抢**：通信 DMA 与访存密集算子（MatMul）并发争 HBM 带宽，实测可拖累 20–40%（Hermes 论文）——通算重叠收益打折时查算子排布错峰；
- **RDMA 重传 / 小包**：带宽不达标先查链路（光模块/交换机 QoS/PFC 与 `HCCL_RDMA_SL` 一致性）；小消息多 → 增大 batch / 梯度融合。

### 4.3 并行策略选择

- **通信开销理论顺序：pp < dp < ep < cp < tp（依次增加）**——按需取满足显存的最小开销组合；
- 显存不够先 TP 再 PP；序列太长激活大 → CP + SP；MoE → EP（专家过小用 ETP）；
- FSDP（PyTorch 原生系）：

| 模式 | 等价 | 说明 |
| --- | --- | --- |
| `NO_SHARD` | DDP | 不切分 |
| `SHARD_GRAD_OP` | Zero-2 | 切梯度+优化器状态 |
| `HYBRID_SHARD` | Zero-3 | 再切权重 |
| 2D mesh + `HYBRID_SHARD` | HSDP | FSDP 组间 DDP |

不支持 Zero-1；<7B 小模型建议 Zero-2（`reshard_after_forward=False`）。

- Megatron：`use_distributed_optimizer=True`（优化器状态切分到 DP 域）。

### 4.4 快慢卡与负载均衡

- 集合通信同步执行 → **木桶效应**：一个慢卡拖垮全集群；hccl_statistic 看各 rank 通信时间均衡度，timeline 看哪张卡在等；
- MoE：EPLB 动态均衡专家；数据侧：verl Databalance（数据重复按实例交错而非连续，避免难题堆同一实例）实测 2推32k 从 3h → 1.5h；
- RL 场景：推理实例间完成时间差 >2h 会引发 HCCL 超时——负载均衡优先于单点提速。

## §5 数据 / IO 维度

| 类别 | 手段 |
| --- | --- |
| DataLoader 参数 | `num_workers`（图像/视频 4–8 起步；解码不是瓶颈时勿堆太多反增进程开销）、`pin_memory=True`、`persistent_workers=True` |
| 代码技巧 | Data prefetcher 预取；Infinite DataLoader 消 epoch 间空档 |
| 数据形态 | 压缩/编码格式会引发解压解码、加重 CPU → host bound：**预转二进制缓存**、轻量化数据加载 |
| 硬件 | 数据放 NVMe；共享存储注意 IO 瓶颈；`lscpu` 查 NUMA（一般 4 或 8 个） |
| 读取拓扑 | **每卡各自读取最优**；"0 卡读取 + 广播给其他卡"常严重劣化 |
| NPU 预处理慢的模型（如 dlrm） | 预处理放回 datasets，用 CPU 多 num_workers |

实测锚点（MindSpore ResNet50）：`num_parallel_workers` 1→12，迭代间隙 72.8ms→0.25ms，单 step 90ms→18.07ms。

## §6 显存维度（显存换吞吐的阶梯）

顺序：低成本 → 高成本，每升级一级都重测吞吐与精度。

### 6.1 batch 上调

GPU 推荐全局 batch 起步 → 逐档上调（×2、+50%、+25%…）至显存 90–95% → **回退一档**留波动余量（梯度/缓冲峰值会变）。

### 6.2 AMP

- fp16 autocast + GradScaler（起步 `Loss scaler reducing loss scale` 连续下调后回稳属正常校准，不修）；
- NPU 上 bf16 免 scaler 更稳；HCCL 不支持 fp64 集合通信（指标同步 allreduce / 权重 broadcast 用 fp32）。

### 6.3 内存池（`PYTORCH_NPU_ALLOC_CONF`）

| 参数 | 用途 | 实测 / 说明 |
| --- | --- | --- |
| `expandable_segments:True` | 虚拟内存（可扩展段），虚拟/物理地址分离减碎片 | verl 异步训练 64 卡显存 45G→40G |
| `max_split_size_mb:<MB>` | 大于该值的内存块不切分，减少碎片（OOM + 大量非活动切分块时） | RL 长序列场景每步省 0.5–1G |
| `garbage_collection_threshold:<0-1>` | 超阈值主动回收最先申请/长期未复用块 | 与 `per_process_memory_fraction` 配合 |
| `per_process_memory_fraction:<0-1>` | 多进程共卡时限制单进程比例 | 防 A 进程吃光致 B OOM |
| `throw_on_npumalloc_oom:True` | OOM 前预防式拒绝，跳过释放重试流程 | 重试流程本身有性能代价 |

多参数逗号连接。OOM 排查用内存快照（memory snapshot，memory_viz 可视化）。注意：RL 共卡训推场景虚拟内存可能因显存释放机制受限（先确认架构允许可安全启用）。

### 6.4 重计算 / Swap 阶梯（省显存，代价递增）

1. **select 重计算**：只重算热点模块（如 MLP）——粒度细开销小，优先；
2. **full 重计算**：对前若干层整层重算（`recompute-num-layers` + `recompute-granularity full`）；
3. **通信重计算**：TP/EP 引入的 AllGather/ReduceScatter 激活单独重算（可与上两项叠加）；
4. **Swap**：激活换出到 CPU 内存、反向前预取回 NPU（`swap-attention`、layer_swap / op_swap）——PCIe 带宽换显存，靠预取隐藏延迟；
5. Megatron/AscendFactory 参数对照：`recompute-method uniform|block`（显存有余用 block）、`recompute-activation-function(+num-layers)`、`disable_gradient_checkpointing` + `recompute_layers_ratio`（比例越大越省显存越慢）。

### 6.5 切分类

ZeRO/FSDP（见 §4.3）、分布式优化器、PP 手工层数均衡（§3.5）。

## §7 Profiling 工具箱

### 7.1 torch_npu.profiler（代码内嵌）

完整模板见 `scripts/profile_patch.py`。关键参数：

| 参数 | 说明 |
| --- | --- |
| `activities=[CPU, NPU]` | 两侧都采 |
| `schedule(wait/warmup/active/repeat/skip_first)` | `skip_first` 跳过编译预热 step |
| `on_trace_ready=tensorboard_trace_handler(dir)` | 落盘 |
| `record_shapes / with_stack / with_modules / with_flops / profile_memory` | 按需开，开销递增 |
| `experimental_config=_ExperimentalConfig(...)` | `export_type`（Text/Db）、`profiler_level`（Level0/1）、`aic_metrics`、`l2_cache`、`gc_detect_threshold` 等 |

新版本另有 `dynamic_profile`：不修改代码、训练中随时启停采集。同一进程内 profiler 与 msprof 采集二选一。

### 7.2 msprof（命令行，不改代码）

```bash
msprof --application="python3 train.py" --output=./prof_data
msprof --export=on --output=./prof_data          # 重新解析
msprof-analyze advisor all -d ./prof_data         # 自动专家建议（html+xlsx）
```

compare_tools：GPU→NPU 迁移前后 / NPU 版本间性能比对。

### 7.3 输出解读

| 文件 | 内容 | 用法 |
| --- | --- | --- |
| `op_statistic_*.csv` | 按算子类型汇总调用次数/总耗时 | Total Time 降序找热点算子 |
| `hccl_statistic_*.csv` | 集合通信算子统计 | 通信占比、rank 间均衡 |
| `msprof_*.json` | Timeline + HCCL 层级 + Overlap Analysis | 通算掩盖视图 |
| `*.trace.json` | chrome tracing 格式 | MindStudio Insight / tensorboard 可视化 |

Timeline 三区：CANN 层（Runtime/Node）→ NPU 层（各 Stream 任务流/迭代轨迹）→ 详情（点色块）。

### 7.4 MindStudio Insight 场景选择

| 问题 | 入口 | 重点视图 |
| --- | --- | --- |
| 整体慢 / 卡间不均 / 通信异常 | 系统调优 | Summary、Communication、Timeline、Host Bound |
| 单算子耗时高 / 源码热点 | 算子调优 | Timeline、Source、Details、Cache |
| OOM / 内存持续增长 | 内存调优 | MemScope、PyTorch Snapshot、调用栈火焰图 |

Host Bound 分析路径：Timeline → Host Bound 问题分析案例。单卡性能慢：Timeline → Operator → Memory；集群通信慢/快慢卡：Summary → Communication → Timeline。

### 7.5 常驻监控（非侵入）

- `npu-smi info`：利用率、显存水位、卡型号；
- `top` / `pidstat`：python 进程单核打满 = CPU 回退或下发瓶颈信号；
- 磁盘自查：profiler 数据占空间大，防写满。

## §8 实测收益案例库（预期锚点，均来自公开来源）

| 场景 | 手段 | 实测收益 | 来源 |
| --- | --- | --- | --- |
| DAPO RL 后训练 host bound（拖尾 free 20%+） | taskqueue L2 | 吞吐 +10% | 昇腾社区 20260126 |
| DAPO RL 后训练 | RotaryMul/RmsNorm/Swiglu 融合算子替换 | e2e +8% | 同上 |
| Qwen3-30B-A3B 异步训练 | HCCL_OP_EXPANSION_MODE=AIV | +7% | 昇腾社区 20260326 |
| Qwen3-30B-A3B | jemalloc（LD_PRELOAD） | +7% | 同上 |
| Qwen3-30B-A3B | PYTORCH_NPU_ALLOC_CONF 虚拟内存 | 显存 45G→40G | 同上 |
| Qwen3-30B-A3B | 专家权重 stack 预处理 | 训练时间 −15% | 同上 |
| Qwen3-30B-A3B | sp 切分策略 8→2 | 训练时间 −50% | 同上 |
| Qwen3-30B-A3B（free 61%，nonzero 同步） | grouped matmul 融合消除动态 shape | 训练时间减半 | 同上 |
| Qwen3-235B 长序列 RL | MC2 融合算子 | 单步 −6.7% | 昇腾社区 20260109 |
| Qwen3-235B 长序列 RL | max_split_size_mb 抗碎片 | 每步省 0.5–1G 显存 | 同上 |
| Qwen3-235B 2推32k | Databalance 交错数据 | 3h → 1.5h | 同上 |
| MobileNetV1 AMP | NpuFused 亲和优化器 | 每秒图片数提升（官方案例） | 华为云博客 412890 |
| 动态 shape 模型 | 算子二进制（jit_compile=False） | step 1.4s→1.2s | 同上 |
| VGG16 多卡 | 梯度融合（通信 21.8→3.6ms） | 单步 76.5→56.6ms | Hermes ATC'25 |
| Megatron MoE alltoall | `--moe-zero-memory level0` | +10% | MindSpeed 26.2 文档 |
| BLOOM-176B 96 卡 PP | manual layer allocation 免重计算 | 峰值内存 −11.9%，性能 +40% | 昇腾社区 Pipeline 内存优化文档 |
| ResNet50（MindSpore） | num_parallel_workers 1→12 | step 90ms→18ms | MindSpore Insight 文档 |
| taskqueue 官方口径 | L1/L2 下发流水 | 下发延迟降 5–20% | TorchNPU 官方文档 |

使用方式：给用户报预期收益时引用本表量级，注明"以实测为准"；超出表中量级 3 倍以上的宣称要打问号。

## §9 来源清单

**官方文档（权威口径）**

1. TorchNPU 环境变量—TASK_QUEUE_ENABLE：https://github.com/Ascend/pytorch/blob/master/docs/zh/api/environment_variable/op_execution/TASK_QUEUE_ENABLE.md
2. TaskQueue 并行下发（开发者笔记）：https://github.com/Ascend/pytorch/blob/master/docs/zh/developer_notes/operator_dispatch/taskqueue/taskqueue_parallel_delivery.md
3. TorchNPU 环境变量—CPU_AFFINITY_CONF：https://github.com/Ascend/pytorch/blob/master/docs/zh/api/environment_variable/performance_tuning/CPU_AFFINITY_CONF.md
4. TorchNPU 环境变量—PYTORCH_NPU_ALLOC_CONF：https://github.com/Ascend/pytorch/blob/master/docs/zh/api/environment_variable/memory_management/PYTORCH_NPU_ALLOC_CONF.md
5. TorchNPU 内存管理总览：https://github.com/Ascend/pytorch/blob/master/docs/zh/developer_notes/memory_management/memory_resource_overview.md
6. Ascend PyTorch Profiler 用户指南：https://github.com/Ascend/pytorch/blob/master/docs/zh/developer_notes/ascend_pytorch_profiler_user_guide.md
7. Profiler 快速入门（mindstudio-profiler-docs）：https://mindstudio-profiler-docs.readthedocs.io/zh-cn/latest/torch_npu_profiler/source/getting_started/quick_start
8. MindStudio Insight 场景选择指引：https://mindstudio-profiler-docs.readthedocs.io/zh-cn/latest/msinsight/source/user_guide/overview
9. 系统调优数据说明（Host Bound 路径）：https://github.com/Ascend/msinsight/blob/master/docs/zh/user_guide/system_tuning/system_tuning_overview.md
10. 性能问题通用定位指南（计算/通信/下发四维度）：https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/practicalcases/GeneralPerformanceIssue/toolsample6_002.html
11. PyTorch 训练模型迁移调优指南—性能调优（融合优化器）：https://www.hiascend.com/document/detail/zh/Pytorch/60RC2/ptmoddevg/trainingmigrguide/performance_tuning_0028.html
12. 使用自定义融合算子（下发性能优化）：https://www.hiascend.com/document/detail/zh/canncommercial/700/modeldevpt/ptmigr/AImpug_000076.html
13. 数据加载优化：https://www.hiascend.com/document/detail/zh/Pytorch/60RC3/ptmoddevg/trainingmigrguide/performance_tuning_0019.html
14. ModelZoo 通信优化方法（HCCL_RDMA_TC/SL 等）：https://www.hiascend.com/en-sg/document/detail/en/ModelZoo/traditional_model_train/PyTorch/docs/en/performance_tuning/performance_tuning_methods/communication_basics_overview.md
15. HCCL_INTRA_ROCE_ENABLE（CANN 8.5 环境变量参考）：https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/maintenref/envvar/envref_07_0082.html
16. HCCL 集合通信算法：https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha002/hccl/hcclug/hcclug_000006.html
17. hccl_statistic 性能数据文件：https://www.hiascend.com/document/detail/zh/canncommercial/800/devaids/devtools/profiling/atlasprofiling_16_0066.html
18. TorchNPU torch.compile 动态 shape：https://github.com/Ascend/pytorch/blob/master/docs/zh/user_guide/torch_compile/dynamic_shape.md
19. Profiling 训练场景指南（Dequeue 间隙建议）：https://www.hiascend.com/doc_center/source/zh/canncommercial/63RC2/devtools/auxiliarydevtool/atlasprofiling_16_0007.html

**实战文章（收益锚点）**

20. 基于昇腾的 verl+Dense 模型+DAPO RL 后训练性能优化实践：https://www.hiascend.com/developer/techArticles/20260126-1
21. Qwen3-30B-A3B 异步训练场景性能优化实践：https://www.hiascend.com/developer/techArticles/20260326-7
22. Qwen3-235B+verl+DAPO 长序列 RL 昇腾调优实践：https://www.hiascend.com/developer/techArticles/20260109-1
23. NPU 上 PyTorch 模型调优问题案例（华为云）：https://bbs.huaweicloud.com/blogs/412890
24. Accelerating Model Training on Ascend Chips（Hermes, USENIX ATC'25）：https://www.usenix.org/system/files/atc25-zhou.pdf
25. verl 昇腾性能调优指南（并行策略/融合算子开关）：https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/dev_guide/performance/perf_tuning_on_ascend.html
26. LLaMA-Factory NPU 训练（use_v1_kernels / fa2）：https://llamafactory.readthedocs.io/zh-cn/latest/multibackend/npu/npu_training.html
27. ModelArts AscendFactory 配置调优（并行/重计算参数）：https://support.huaweicloud.com/intl/zh-cn/bestpractice-modelarts/modelarts_llm_train_590615.html
28. MindSpeed MoE zero-memory / dispatcher 优化：https://www.hiascend.com/document/detail/zh/MindSpeed/2620/msal/MindSpeed_Core/docs/zh/features/megatron_moe/megatron-moe-zero-memory.md
29. MindSpore 性能调优指南（Step Trace 分解口径）：https://www.mindspore.cn/mindinsight/docs/zh-CN/r2.3/performance_tuning_guide.html
30. MindSpore Transformers 训练显存优化（重计算/Swap 阶梯）：https://www.mindspore.cn/mindformers/docs/zh-CN/stable/feature/memory_optimization.html
31. vLLM Ascend 优化与调优（AIV 等）：https://docs.vllm.ai/projects/ascend/zh-cn/latest/developer_guide/performance_and_debug/optimization_and_tuning.html

> 注意：文档 URL 随版本演进会失效，失效时以 hiascend.com 文档中心搜索关键词为准：TASK_QUEUE_ENABLE、CPU_AFFINITY_CONF、HCCL、性能调优、算子下发、融合优化器。
