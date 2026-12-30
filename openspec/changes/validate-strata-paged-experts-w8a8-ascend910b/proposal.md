# Proposal

## Why

910B4-1 上已有 Qwen3.6-35B-A3B W8A8 权重，且 SGLang #55217 的 W8A8 NZ 分页实现与本机权重布局最接近。现有 W4 实验无法证明该上游路径适配本机 ModelSlim W8A8、arch22 或服务负载，因此需要独立、可回滚的 W8 正式验证 change。

## What Changes

- 以固定 SGLang #55217 commit 为主要实现参考，将所需功能隔离回移到镜像实际 checkout 对应的源码分支，并生成独立候选容器。
- 冻结 W8 checkpoint、statefix、基线镜像与候选镜像身份；先建立 W8 全驻留并发基线，再逐步验证分页、图执行、HBM 与吞吐。
- 将 graph-only 纳入候选正式验证；MTP2 与分页联合执行作为未覆盖的后续兼容性工作，不作为本 change 的默认通过条件。
- 保留 W4 既有 change 与证据，不将 W8 结果折算为 W4 结论。

## Capabilities

### New Capabilities
- `w8a8-paged-expert-validation`：在 Ascend 910B W8A8 ModelSlim 权重下，有界驻留并精确执行路由专家，同时验证可回滚部署、graph-only 覆盖及同权重资源和性能结果。

### Modified Capabilities
无。

## Impact

影响 SGLang Ascend MoE runner、paged-expert 格式识别与 store、NPU 映射/拷贝路径、容器镜像构建和 W8 基准证据。实验固定 910B4-1（arch22）、现有 W8 checkpoint、statefix 和原始镜像 digest；候选代码与产物隔离，权重只读挂载。不会改写 W4 change、发布生产镜像或声称 MTP2 分页兼容。
