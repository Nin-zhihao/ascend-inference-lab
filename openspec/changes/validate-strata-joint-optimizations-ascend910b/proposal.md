# Proposal

## Why

独立测得的加速比只适用于当时的后端、负载和其他开关。若把单项未达标直接当成淘汰依据，后续验证会错过能相互掩盖开销或共同减少搬运的组合。

## What Changes

- 从[社区复现](../reproduce-strata-w8-paging-ascend910b/design.md)和历史 W8 试验恢复候选，登记实际依赖、互斥、资源限制和复测条件。每个仅因性能被搁置的候选至少进入一次有技术依据的组合对照。
- 新增可审计的联合验证流程。用四组对照识别交互，用受约束的组合对照处理不独立的开关；从单层回放逐步推进到 C8/C16 整模服务，保留不同路线。
- 联合验证是本轮新候选进入正式验收的必经阶段。冻结完整组合后逐项关闭可选能力，核对完整方案的边际收益和代价，允许有效负结论和零推荐。

## Capabilities

### New Capabilities

- `strata-joint-optimization-validation`: 对联合候选追踪历史证据、验证可执行性、测量协同与边际贡献，并将同一冻结方案送交正式验收。

### Modified Capabilities

无。

## Impact

面向单卡 910B4-1 的 Qwen3.6-35B-A3B ModelSlim W8A8 实验。复用现有工具与独立镜像，在隔离源码中补足可开关的组合能力。对外接口、历史成绩和 V2 验收阈值不变。向[混合调度及正式验证](../integrate-strata-hybrid-scheduler-ascend910b/tasks.md)交付清单与证据，不要求先完成其正式验收。
