# -*- coding: utf-8 -*-
"""
NPU 训练 Profiling 采集补丁模板（torch_npu.profiler）
====================================================
用途：在既有训练脚本中采集 Ascend PyTorch Profiler 数据（CPU + NPU 双侧活动），
     产出 trace 与 summary，供 MindStudio Insight / tensorboard / CSV 分析。

用法（不改训练逻辑，只把训练循环包进 with 块）：
    from profile_patch import make_profiler

    prof = make_profiler(output_dir="./prof_npu", skip_first=10, active=2)
    with prof:
        for step, batch in enumerate(loader):
            train_one_step(model, batch, optimizer, criterion)  # 原有循环体
            prof.step()                                          # 必须调用，与 schedule 配套

采集原则（务必遵守，否则数据会误导诊断）：
    1. skip_first 跳过编译/预热 step，只采稳态（首个 epoch 慢是正常现象，不是瓶颈）；
    2. active 不要太大：每个 step 的 trace 数据量可观，注意磁盘空间（先 df 检查）；
    3. 采集本身有开销：采集期的 s/it 不能当性能基线，基线用非采集稳态日志；
    4. 同一进程内 profiler 与 msprof 命令行采集二选一，不可混用；
    5. 多卡默认只对 1 个 rank 采集（省资源）；对比快慢卡时才多 rank 开。
"""
import torch_npu


def make_profiler(
    output_dir="./prof_npu",
    wait=1,
    warmup=1,
    active=2,
    repeat=1,
    skip_first=10,
    level=1,
    with_stack=False,
    record_shapes=False,
    profile_memory=False,
):
    """构建 torch_npu.profiler 上下文管理器。

    参数：
        output_dir:   trace 落盘目录（tensorboard_trace_handler 自动按 step 命名）
        wait/warmup/active/repeat: schedule 四参数；active 是真正采集的 step 数
        skip_first:  跳过前 N 个 step（编译/缓存预热）
        level:       ProfilerLevel（0=基础，1=更详细；更详细开销更大）
        with_stack:  记录 Python 调用栈（定位代码热点用，开销大，按需开）
        record_shapes: 记录算子输入 shape（定位动态 shape 问题时开）
        profile_memory: 记录内存分配（OOM/碎片分析时开）
    """
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        export_type=[torch_npu.profiler.ExportType.Text],
        profiler_level=(
            torch_npu.profiler.ProfilerLevel.Level1
            if level >= 1
            else torch_npu.profiler.ProfilerLevel.Level0
        ),
        aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
        l2_cache=False,
        op_attr=False,
        data_simplification=False,
        record_op_args=False,
        gc_detect_threshold=None,
    )
    return torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        schedule=torch_npu.profiler.schedule(
            wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(output_dir),
        record_shapes=record_shapes,
        profile_memory=profile_memory,
        with_stack=with_stack,
        with_modules=False,
        with_flops=False,
        experimental_config=experimental_config,
    )


# ---------------------------------------------------------------------------
# 分析速查（采集完成后按顺序看）：
# 1. op_statistic_*.csv —— 按算子类型汇总：Total Time 降序，热点算子上榜即计算/回退线索
# 2. hccl_statistic_*.csv —— 集合通信统计：通信占比、各 rank 通信时间是否均衡（快慢卡）
# 3. msprof_*.json —— MindStudio Insight 导入：
#      - Timeline 看 step 四分解：迭代间隙（数据）/ 计算 / 拖尾（通信+优化器）/ Free（下发）
#      - Overlap Analysis 看通算掩盖效果
#      - Host Bound 视图看下发瓶颈
# 4. 也可用命令行自动体检：msprof-analyze advisor all -d <output_dir>
# ---------------------------------------------------------------------------
