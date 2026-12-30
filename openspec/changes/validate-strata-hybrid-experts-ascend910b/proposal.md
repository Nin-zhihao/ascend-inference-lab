# Proposal

## Why

目标是在 Ascend 910B 上用有限 HBM 服务专家权重无法全驻留的 Flash 级 MoE。Strata 在小批次把驻留专家交给 GPU、冷专家交给 CPU，在较大 prompt 上又将权重流式送入 GPU。上一轮 910B 逐行 D2D 虽减少 H2D，但 C8 吞吐下降 18.8%。本次要确定什么时候搬权重、什么时候搬激活、两端何时能并行。Qwen3.6-35B-A3B 提供低成本且可全驻留的精确参照。

## What Changes

- 以 SGLang 为实验载体，比较全驻留、精确按需换入、SGLang + KTransformers 冷专家 CPU 执行，并根据测量决定是否按阶段组合。
- 用同一层和相同路由先找交叉点，再在 35B 验证精度、服务吞吐、内存与长 prefill 干扰。KT 同源异量化仅作有标识的摸底。
- 将 Flash 级模型实测设为后继里程碑。35B 阶段交付部署资源预算和进入条件，具体 checkpoint 与服务器在进入下一阶段前冻结。

## Capabilities

### New Capabilities

- `hybrid-expert-execution`：在受限专家槽预算下精确选择执行位置，合并专家贡献，并区分同权重收益、异量化观测与部署容量。

### Modified Capabilities

无。

## Impact

涉及 SGLang Ascend runner、专家分页、KT CPU 后端与 NPU 回调、ModelSlim 权重适配，以及共用的精度和服务基准。既有 vLLM-Ascend 变更提供可复用证据和外部基线。实现和性能结果归属独立的实验环境与证据目录。
