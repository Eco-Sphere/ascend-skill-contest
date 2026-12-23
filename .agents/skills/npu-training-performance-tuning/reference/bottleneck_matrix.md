# 症状 → 诊断 → 手段速查矩阵

按"你看到了什么"组织的第一反应表。每行：典型症状 → 定位证据（怎么确认）→ 处理手段（对应 `npu_tuning_reference.md` 章节）。

## 一、总控症状（先看这里分流）

| 症状 | 第一步定位 | 分流 |
| --- | --- | --- |
| 训练整体慢，说不清哪慢 | 跑 profiler（`scripts/profile_patch.py`），看 step 时间四分解 | 按 gap/计算/拖尾/Free 占比分流到下表 |
| 吞吐远低于同型硬件公开数据 | 用 mfu-calculator 技能算 MFU 等级 | <20% 必有结构性瓶颈，按四分解归因 |
| 多卡扩展性差（加卡不加速） | hccl_statistic + 各 rank timeline | 通信维度（§4），查快慢卡 |
| 跑几小时后变慢 / OOM | 内存快照 + 显存水位曲线 | 显存碎片（§6.3）、数据泄漏、缓存堆积 |

## 二、Host / 下发维度（昇腾最常见隐藏瓶颈）

| 症状 | 定位证据 | 手段（reference §） |
| --- | --- | --- |
| NPU 利用率低（`npu-smi info`） + `top` 见 python 进程单核打满 | timeline Free 占比高；Dequeue 有间隙 | 环境变量免费项（§1）→ 绑核+高性能模式（§2.3/2.4）→ 亲和优化器（§3.2）→ 小算子融合（§2.5） |
| 大量连续小算子（element-wise/reshape/transpose 串）耗时占比高 | op_statistic.csv 小算子上榜 | 小算子融合（§2.5）、融合算子（§3.1） |
| AMP 下优化器 step（参数更新）耗时长 | timeline 中 optimizer 段长 | NpuFused 亲和优化器（§3.2） |
| 算子走 CPU 回退 | top 单核打满 + NPU 空转；profiler 定位到具体算子（如 `aten::_linalg_det`） | 等价数学展开消除（§2.6） |
| 动态 shape 反复编译 | 首轮后仍有编译日志；shape 多变 | 算子二进制 `jit_compile=False`（§2.7）、torch.compile 分档/符号化 |
| Python 逻辑重（循环采样、逐张量处理） | with_stack 火焰图 | 重构为批处理/张量化；ACL Graph（§2.8，注意与 taskqueue L2 冲突） |
| Host 内存分配慢/碎片 | 长跑后 host 内存上涨 | jemalloc（§2.9） |

## 三、数据 / IO 维度

| 症状 | 定位证据 | 手段（reference §） |
| --- | --- | --- |
| 迭代间隙（gap）占比高 | Step Trace：gap >1ms 即异常 | num_workers/pin_memory/persistent_workers（§5） |
| 数据增强 CPU 密集（Mosaic/解码/resize） | gap 高 + CPU 多核打满 | prefetcher 预取、预转二进制缓存（§5） |
| epoch 交界处卡顿 | 每 epoch 首步慢 | persistent_workers=True、Infinite DataLoader（§5） |
| 共享存储/NVMe 争抢 | iostat 磁盘 util 打满 | 数据本地化、NVMe（§5） |
| 跨 NUMA 访存慢 | lscpu 对照进程绑核位置 | 绑核 + NUMA 亲和（§2.3） |
| 0 卡读取+广播给各卡 | 代码里 rank0 读数据再 broadcast | 改每卡各自读取（§5） |

## 四、通信维度

| 症状 | 定位证据 | 手段（reference §） |
| --- | --- | --- |
| 拖尾（tail）占比高：优化器+AllReduce 串行 | timeline 拖尾段长；Overlap Analysis 显示未掩盖 | 通算重叠：DDP 分桶/梯度分段/overlap 开关（§4.1） |
| AllReduce/AllGather 耗时高 | hccl_statistic.csv 通信算子上榜 | HCCL 变量（§4.2）、增大 bucket、MC2（§3.1） |
| 通信带宽不达标 | 对比理论带宽（HCCS/RoCE 口径） | 查链路：光模块/交换机 QoS/`HCCL_RDMA_TC`/`HCCL_RDMA_SL` 与 PFC 一致（§4.2） |
| 卡间耗时波动大 / 快慢卡 | 各 rank 通信时间不均 | 木桶效应：定位慢卡（负载/温度/网络）；绑核（§2.3）；EPLB/Databalance（§4.4） |
| 小消息多、带宽利用率低 | 通信次数多单次小 | 增大 batch、梯度融合（§4.1/§4.2） |
| MoE all2all 慢 | EP 通信未隐藏 | dispatcher overlap 开关、moe-zero-memory（§3.4） |
| 计算与通信重叠后仍慢 | 重叠率低于预期 | HBM 带宽争抢：算子排布错峰（§4.2） |

## 五、计算维度

| 症状 | 定位证据 | 手段（reference §） |
| --- | --- | --- |
| NPU busy 但吞吐低（利用率高仍慢） | 计算段占比最高 | 融合算子（§3.1）→ 亲和优化器（§3.2）→ 格式/连续性（§3.3） |
| attention/norm/激活小算子串热点 | op_statistic 上榜 | npu_fusion_attention / RmsNorm / SwiGLu / RotaryMul（§3.1） |
| transdata/格式转换算子上榜 | op_statistic 出现格式转换类 | 布局匹配（ND/NZ）、先 contiguous（§3.3） |
| MoE：nonzero/动态索引同步、free 61% | profiler 显示 host-device 同步 | 消除动态 shape、grouped matmul 融合（§3.4） |
| MoE：transpose/stack 耗时 40%+ | op_statistic 专家相关算子上榜 | 专家权重 stack 预处理（§3.4） |
| 重计算导致吞吐低 | 开着重计算且显存有余 | 缩小重计算范围/block 模式/PP 层数均衡免重算（§3.5、§6.4） |
| 矩阵乘算子本身慢 | 单算子耗时 vs 理论值 | 查 dtype（fp16/bf16）、维度是否切太碎（TP 过大）、grouped GEMM（§3.4） |

## 六、显存维度

| 症状 | 定位证据 | 手段（reference §） |
| --- | --- | --- |
| batch 上不去（显存 60% 就 OOM 前兆） | npu-smi 水位 | 内存池参数（§6.3）→ AMP（§6.2）→ 重计算阶梯（§6.4）→ ZeRO/FSDP（§4.3） |
| OOM | 报错 + 水位曲线 | 内存快照定位；max_split_size_mb 抗碎片；expandable_segments（§6.3） |
| 长跑显存缓慢上涨 | 水位曲线爬坡 | 碎片/泄漏：gc threshold、快照归因（§6.3） |
| 多进程共卡互相 OOM | 水位互挤 | per_process_memory_fraction（§6.3） |
| 显存富余但吞吐一般 | 水位 <80% | batch 逐档上调至 90–95% 回退一档（§6.1） |

## 七、环境与版本类（先排除再深挖）

| 症状 | 定位证据 | 手段 |
| --- | --- | --- |
| 首 epoch 特别慢 | 仅首轮 | 算子编译+数据预热，正常，不修；稳态从第 2 epoch 起测 |
| 换版本后变慢 | 版本对照 | compare_tools 比对（reference §7.2） |
| 建链超时/首轮通信卡住 | HCCL 超时报错 | `HCCL_CONNECT_TIMEOUT=7200`；多网卡查 `HCCL_SOCKET_IFNAME`（内网 IP 物理网口） |
| 平台注入环境变量与脚本互相覆盖 | env 排查 | 启动脚本检测 `etp_running_flag` 等平台标记再决定是否 export |
