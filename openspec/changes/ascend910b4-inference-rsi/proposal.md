# Proposal

## Why

910B4 推理优化目前依赖人工串联 profiling、候选实现、构建、正确性和性能复测；通用 Agent 缺少与本项目冻结基准、CANNBot 知识和设备保护规则对接的可靠闭环。需要建立独立的实验控制器，让 Agent 能基于 910B4 证据提出并验证小范围候选，同时由固定评测规则决定晋级，缩短优化周期并保留可复核证据。

## What Changes

- 新增面向 Ascend 910B4 的推理优化自迭代控制能力，串联环境冻结、基线测量、profiling、诊断、候选生成、构建、正确性门禁、设备实验、性能裁决和停止条件。
- 通过 CANNBot 适配层调用推理优化与 Ascend C 算子优化能力；增加 910B4 专属诊断规则，将服务指标、运行时计数和 NPU trace 映射为带证据的候选建议。
- 为 SGLang 提供首要服务适配器，并定义 vLLM-Ascend 适配边界；复用 `experiments/ascend910b` 已有基准、审计、远端执行、profiling 和证据归档工具。
- 将每轮改动限制在隔离候选工作区和允许路径；评测器、冻结输入、基线身份和验收门槛不可由候选 Agent 修改。通过的候选可进入下一轮实验，但不得自动合入引擎主线。
- 在正式上板前执行构建与正确性门禁；通过后按单设备队列运行配对性能实验，检查逐场景回退、运行身份、CPU 亲和性、NPU 健康和温度保护条件。
- 归档候选 diff、profile、原始指标、环境指纹、裁决原因和负结果；只将经验证且带适用条件的知识反馈给后续 Agent 轮次。

## Capabilities

### New Capabilities

- `ascend-inference-optimization-loop`: 描述 910B4 推理优化 Agent 的受控迭代、CANNBot 诊断协作、服务与设备实验执行、不可变裁决门禁、证据留存和人工晋级边界。

### Modified Capabilities

无。`native-910b4-fastpath` 继续定义推理引擎执行路径及其性能验收；本 change 定义驱动候选发现和验证的工具行为。

## Impact

- 影响 `experiments/ascend910b` 的实验入口和证据格式，新增 RSI 控制器、CANNBot 诊断适配器、SGLang 服务适配器及 vLLM-Ascend 扩展接口。
- 运行依赖目标机可用的 CANN、驱动、Ascend C 工具链、CANNBot 能力和现有推理服务环境；控制器需要通过受限 runner 调度 910B4 实验，不向 Agent 暴露任意远端 shell。
- 本 change 建立工具和验收流程，不实现新的推理 kernel、不重构 SGLang/vLLM 引擎，也不修改主线代码或自动提交/合并候选。
