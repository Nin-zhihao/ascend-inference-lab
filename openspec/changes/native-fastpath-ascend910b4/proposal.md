# Proposal

## Why

当前 910B4 优化工作主要集中在专家分页、专家卸载和混合执行，已有数据表明这些路径能够节省 HBM，但在模型可以完整驻留时仍明显落后于全驻留 Decode Graph 基线。Magnon 和 Seppia 的经验表明，较大的端到端收益来自静态工作区、固定批形状、图重放、专用量化算子和低同步运行时的组合；现在需要在 Ascend 910B4 上建立一个可验证的原生 NPU fast path，判断哪些收益能够迁移到 SGLang 和 CANN/AscendC 栈。

## What Changes

- 固定单卡 `Ascend 910B4-1`、`arch22`、CANN 9.0.0 和 Qwen3.6-35B-A3B W8A8 作为首个目标组合，建立可复现的 SGLang full-resident B0 基线。
- 新增面向 910B4 的原生 fast path capability，覆盖静态 batch bucket、静态 workspace、设备侧 metadata、ACLGraph replay、Host/NPU 同步控制和热点算子接入边界。
- 以 SGLang NPU 为主实现载体，以 vLLM-Ascend 作为独立功能与性能参照；两者使用同一模型、同一负载和同一资源约束，禁止拼接不同模式的成绩。
- 通过 profiling 确认 MoE dispatch/combine、W8A8 expert GEMM、Attention/KV 写入和采样路径中的主要瓶颈，再选择 AscendC/CANNBot 或现有 CANN 算子实现有限的热点优化。
- 定义 SGLang、C++ runtime、AscendC/CANNBot 和可选 Rust 控制面的边界，允许逐步替换已证明的热路径，不要求首轮重写整个推理引擎。
- 建立正确性、graph 覆盖、显存、主机内存、同步、尾延迟和端到端吞吐的分层验收，并保留 stock/B0 回滚身份。
- **BREAKING**：本 change 不修改现有专家分页、混合专家和 CPU INT8 change 的验收结论，也不把分页路径提升为 full-resident 吞吐优化的默认方案。

## Capabilities

### New Capabilities

- `native-910b4-fastpath`: 在单张 Ascend 910B4 上为指定 W8A8 模型提供可观测、可回滚、可验证的静态 NPU 执行 fast path，包括图执行、内存规划、批处理 metadata 和专用热点算子接入。

### Modified Capabilities

无。现有 OpenSpec 变更均是实验验证或专家放置能力，尚未形成需要修改的持久 capability 规格。

## Impact

- 影响 SGLang Ascend NPU runner、模型执行路径、ACLGraph 管理、workspace/KV metadata、W8A8 MoE 和 Attention 热点算子，以及实验与验证工具。
- 需要固定 910B4 服务器、CANN 9.0.0、目标 checkpoint、容器身份、CPU 绑核和基准负载；实验必须避开逻辑 CPU `8-11`，统一使用 `0-7,12-31`。
- 可能新增 C++/AscendC 代码和少量 FFI/runtime glue；Rust 只在 profiling 证明调度或缓存控制面存在收益后进入实现范围。
- 不新增对外 HTTP API，不改变 checkpoint，不覆盖多卡、Ascend 950、W4 或 MTP2 与分页联合路径。
