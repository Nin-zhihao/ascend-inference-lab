# 量化、异构执行与多卡基线

**量化标签不足以定义可比实验。** [ModelSlim v3 检查](../experiments/ascend910b/round2/W4A8-V3.md)显示，Qwen3.6-35B-A3B 的 40 层 × 256 个路由专家 × 3 个投影使用打包 INT4 和逐通道参数，激活按 token 动态 INT8；部分目标层仍为 W8A8，预测层还保留 BF16 张量。全局默认标签不能代替逐张量检查。[审计脚本](../experiments/ascend910b/round2/audit_w4_checkpoint.py)

在同一检查点内比较[执行模式](graph-and-mtp.md)才隔离了调度因素。当前资料不足以给出 W4 对 W8 的配对任务精度或统一加速比。Qwen4 与 Qwen3.6 的结果也不能混算。

## 冷专家放在哪里计算？

[CPU INT8](../experiments/ascend910b/hybrid/w8-55217/cpu-int8/) 尝试在主机直接执行冷专家，区别于图内分页只搬运权重。路由拆分、主机激活量化、结果合并与同步都在关键路径上。现有小规模试跑不足以认定提速。进一步比较需固定专家序列、路由权重和线程布局，分开测量主机计算与跨设备等待。[混合执行设计](../openspec/changes/validate-strata-hybrid-experts-ascend910b/design.md)

## Ascend 950PR

[四卡计划](../experiments/ascend950pr/baseline-plan.md) 针对 DeepSeek-V4-Flash-DSpark，TP4，固定生成 1,024 token。[配置](../experiments/ascend950pr/configs/baseline.json) 与 [统计器](../experiments/ascend950pr/scripts/analyze.py) 可审查；本快照没有完整性能矩阵，不从配置推断吞吐、精度或跨平台扩展效率。
