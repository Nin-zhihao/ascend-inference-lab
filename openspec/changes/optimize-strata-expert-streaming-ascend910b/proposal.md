# Proposal

## Why

首轮 910B 实验验证了 W8A8 精确卸载，但 C8 短诊断中全层回退、同步搬运和低命中预取明显拖慢推理。需要先验证普通 W4A8 能否减少实际搬运字节，再验证按需搬运能否改善并发性能，分别归因量化、卸载与预取的收益。

## What Changes

- 在固定 vLLM-Ascend 0.30、单张 910B4-1、TP1、MRV2 eager 上验证 per-channel `W4A8_DYNAMIC`。先通过真实 NPU 算子与全驻留基线门禁，再接入卸载。若 W4A8 受阻，记录原因并继续独立的 W8A8 搬运优化分支。
- 保留实际 Top-K，以真实路由为准，先优化整层回退的补载方式，再按证据选择分组流水、缓存算法和有界预取。默认关闭专家卸载和新预测器。
- 分开保存诊断、筛选与正式复验。保持前轮 G0–G6 的全部验收门槛；在同一 checkpoint 内比较卸载收益，并单列跨量化结果。
- 将 ACL 图与 MTP 同时开启纳入本轮必测目标：原版和卸载候选先验证实际兼容性，再做同模式性能对照，保留 eager 和单开对照。只使用固定镜像的原生算子；不移植 MXFP、950、跨卡 EP/融合 MC2 或更大模型部署。

## Capabilities

### New Capabilities

- `routed-expert-streaming`: 在 910B 上按实际路由搬运打包专家，并用可复现实验验证其保真与收益。

### Modified Capabilities

无。前置变更 `strata-expert-cache-ascend910b` 的 `routed-expert-offload` 仍是未归档的首版 delta，本变更新增分支，不改写首版范围、勾选项和验收结论。

## Impact

涉及固定源码树中的 `expert_offload`、ModelSlim MoE 绑定、原生 W4A8 方法及 `experiments/ascend910b` 的测量工具。不改变服务 API。上板实验只针对隔离候选；服务窗口、生产恢复和运行验证在 apply 阶段执行。
