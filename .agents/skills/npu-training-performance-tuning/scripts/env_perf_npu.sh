#!/bin/bash
# NPU 训练性能环境变量模板（npu-training-performance-tuning skill）
# ============================================================
# 原则：
#   1. 逐项实测有效才保留——每加一个变量都要有前后对照（s/it、显存）数据；
#   2. 勿整包复制未验证项；已知冲突对不得并存（见文末冲突表）；
#   3. 平台/集群已注入环境（如 etp_running_flag=true）时勿覆盖，先 env | grep 确认。
# 用法：source env_perf_npu.sh   （放在 torchrun 之前）

# ---------- 稳定性（防建链超时，非提速项） ----------
export HCCL_CONNECT_TIMEOUT=7200

# ---------- 算子下发（host bound 首选免费项） ----------
# 二级流水队列：0=关 1=Level1(默认) 2=Level2
# L2 将 workspace 任务迁至二级流水，实测 host bound 场景吞吐 +10%；
# 约束：L2 仅二进制算子场景生效；显存峰值可能上涨（紧张时退回 1）；
#       与 ACL Graph 冲突；ASCEND_LAUNCH_BLOCKING=1 会让本配置失效。
export TASK_QUEUE_ENABLE=2

# ---------- CPU 绑核（host 下发慢 / 卡间耗时波动大） ----------
# 1=粗粒度 2=细粒度（官方推荐）；容器 cgroup 隔离误判时改为 "2,force:1"
export CPU_AFFINITY_CONF=2

# ---------- 通信（按需开启，逐项实测） ----------
# 通信编排下沉 Vector Core，通信时延降低（Qwen3-30B 实测 +7%）
#export HCCL_OP_EXPANSION_MODE=AIV
# Box16 两个 8P 组间用 RDMA 替代 SDMA；PCIe 带宽 <20GB/s 或虚拟化场景
#export HCCL_INTRA_ROCE_ENABLE=1
# RDMA 网卡 QoS 与交换机不匹配、带宽不达标时（TC 须为 4 的倍数，默认 132）
#export HCCL_RDMA_TC=132
# RDMA 服务级别，必须与网卡 PFC 优先级一致（[0,7]，默认 4）
#export HCCL_RDMA_SL=4
# 通信缓冲区（MB），小消息多/分片过多时调大；过大占显存
#export HCCL_BUFFSIZE=200

# ---------- 内存池（OOM / 碎片场景；多参数逗号连接） ----------
# 虚拟内存（可扩展段）：减少碎片（verl 实测 64 卡显存 45G→40G）
#export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# OOM 且存在大量非活动切分内存块时：限制切分抗碎片（实测每步省 0.5~1G）
#export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:1024
# 超阈值主动回收空闲块（与 per_process_memory_fraction 配合）
#export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8

# ---------- Host 分配器（host bound 补充项） ----------
# jemalloc 替换默认分配器（Qwen3-30B 实测 +7%；按实际安装路径调整）
#export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2

# ============================================================
# 已知冲突对（不得同时存在）：
#   - ACL Graph(enforce_eager=False)  ×  TASK_QUEUE_ENABLE=2
#   - ASCEND_LAUNCH_BLOCKING=1        ×  taskqueue（调试变量，性能测完记得清）
#   - HCCL_INTRA_PCIE_ENABLE=1        ×  HCCL_INTRA_ROCE_ENABLE=1
# 共卡训推（RL 框架训练/推理同进程）场景：以上变量互相干扰，逐项实测再定。
# ============================================================
