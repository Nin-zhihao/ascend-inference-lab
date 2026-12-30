# Design

## Context

本设计承接 [proposal.md](proposal.md) 和 [native-910b4-fastpath 规格](specs/native-910b4-fastpath/spec.md)。当前项目已经有多个 910B 专家分页、专家缓存、CPU INT8 和混合执行 change；这些 change 主要回答容量和异构执行问题。本 change 先处理模型完整驻留时的执行效率，避免将分页搬运成本混入原生 fast path 的收益。

目标环境是单张 `Ascend 910B4-1`、`arch22`、CANN 9.0.0，首个模型为 Qwen3.6-35B-A3B ModelSlim W8A8。实验必须使用 `0-7,12-31`，避开逻辑 CPU `8-11`。已有记录显示，W8A8 全驻留 Decode Graph 是当前强基线，图内分页虽然节省约 8.5 GiB HBM，但吞吐明显低于全驻留路径，因此本 change 将 full-resident 作为主路径，分页只保留为容量对照。

Magnon 和 Seppia 的可迁移经验是静态工作区、固定 batch 形状、图重放、批量 kernel、专用量化路径、KV metadata 复用和严格的同步观测；CUDA/PTX、SM 架构、cuBLAS 和 CUDA VMM 实现不能直接移植到 910B。

## Goals / Non-Goals

**Goals:**

- 建立可重复的 SGLang W8A8 full-resident B0 基线和独立 vLLM-Ascend 参照。
- 让 decode 执行形状、workspace、metadata、图覆盖和 fallback 都可观测。
- 通过 profiling 选择最有价值的 910B 热点，优先验证 MoE、W8A8 GEMM、Attention/KV 和采样路径。
- 为 AscendC/CANNBot 算子和 C++ runtime 建立最小、可回滚的集成边界。
- 只有在热点收益成立后，才评估 Rust 是否承担调度、KV metadata 或缓存控制面。
- 用同模式配对实验判断端到端收益，并保留资源收益与吞吐收益的区分。

**Non-Goals:**

- 不在首个 change 中重写完整推理引擎。
- 不将 CUDA kernel、CUDA Graph 或 CUDA VMM 代码直接移植到 910B。
- 不把专家分页、主机专家执行、MTP2 + 分页、W4、多卡或 Ascend 950 纳入首轮正式验收。
- 不修改现有分页、混合专家和 CPU INT8 change 的历史结论或默认开关。
- 不新增 HTTP API，不修改 checkpoint，不部署生产服务。

## Decisions

### 1. 以 SGLang 为主平台，vLLM-Ascend 为参照

SGLang 已经拥有当前 910B 工作区、W8A8 分支、ACLGraph 和专家路径实验资产，适合快速验证模型专用 fast path。vLLM-Ascend 作为独立参照，用于识别图执行、MTP、KV 管理和模型 runner 的平台差异，但不把两个引擎的组件拼接成一个未经验证的运行时。

备选方案是直接从零开发 C++/Rust 引擎。该方案可以获得更强的控制权，但会同时承担 tokenizer、模型加载、采样、调度、KV、图管理、正确性和部署恢复风险，不适合作为第一阶段的性能归因实验。

### 2. 先做全驻留路径，再做容量路径

模型和专家能够完整驻留时，先固定权重、KV、workspace 和 graph 资源，排除 Host/NPU 搬运变量。分页和专家卸载只在后续容量实验中使用，并单独报告 HBM 节省和吞吐变化。

这样可以回答两个不同问题：

- 原生执行是否能提高同一份模型在 910B 上的吞吐和延迟？
- 当模型超过 HBM 时，容量收益是否值得搬运成本？

### 3. 使用有限的静态 decode 形状

首轮登记 `{1, 2, 4, 8, 16, 32}` 等有限 batch bucket，实际采用的 bucket 以 SGLang 当前可用图形状和资源预算为准。请求变化写入固定的 device metadata，普通 slot 变化不得触发整条 graph 重新捕获。

当请求超出登记形状、产生动态控制流或触发不支持的 sampling/模型状态时，系统必须显式记录 fallback。任何带有未解释 fallback 的性能格都不能进入晋级结论。

### 4. 采用两层运行时边界

第一层保留 SGLang 的请求协议、模型生命周期、调度接口和验证工具；第二层只抽取设备执行所需的 POD metadata、workspace、stream/event、graph replay 和算子调用边界。C++ runtime 只承接已经被 profiling 证明的热路径，不复制完整服务框架。

AscendC/CANNBot 算子通过稳定的 C++/Python binding 接入，输入输出、shape、dtype、stride、scale 和同步契约必须显式登记。CANNBot 文档中的 Ascend 950 示例只能作为流水和内存组织参考，不能作为 910B4 指令支持或性能结论。

### 5. profiling 驱动算子选择

先使用 msprof、运行时 telemetry 和现有日志拆分以下时间：

```text
host scheduling
  -> metadata H2D
  -> ACL/graph launch
  -> MoE route/dispatch
  -> expert GEMM + activation
  -> attention/KV write
  -> sampling/readback
```

只选择同时满足以下条件的热点进入 AscendC/CANNBot spike：占主路径显著时间、重复出现于主矩阵、存在可减少的访存或同步、并且能构造独立精度测试。默认候选是 MoE dispatch/combine、W8A8 expert GEMM/activation 和 Attention/KV 写入，但最终顺序由 trace 决定。

### 6. 采用分阶段晋级

```text
P0  身份冻结和 B0 复现
      |
P1  graph / metadata / workspace 可观测
      |
P2  单算子精度与微基准
      |
P3  单请求和并发整模确认
      |
P4  C++ runtime seam 评估
      |
P5  Rust 控制面评估
```

P2 之前不得宣称整模加速。P3 未达到规格中的吞吐和回归门槛时，不进入 P4/P5 的大规模重构。Rust 只有在 profiling 证明 Python 调度、KV metadata 或缓存控制占据可观测比例时才进入实现任务。

### 7. 使用同模式配对和反向消融

每个候选必须与同一 B0 身份配对，固定模型、输入输出长度、并发、采样、graph 配置、KV 预算、容器资源和 CPU 绑核。正式确认使用 AB/BA 交错顺序和独立确认集；结果必须同时报告提交吞吐、TTFT、TPOT、P95、HBM、主机内存、graph replay 和 fallback。

对达到首轮门槛的候选逐项关闭可选优化，确认收益来自哪些因素。若优化只减少 HBM 或扩大容量，则标记为容量收益，不将其并入 full-resident 吞吐收益。

### 8. 保留不可变回滚身份

正式实验至少保留 stock、B0 和候选三类身份。候选失败时只停止具名候选，恢复 B0 或 stock，执行健康检查和冻结请求检查。原始 checkpoint、原始镜像和原始源码不在实验中修改。

## Risks / Trade-offs

- [图形状覆盖不足] 动态序列、sampling 或模型状态可能迫使 eager fallback。→ 先登记形状和 fallback 原因，使用有限 bucket，禁止静默回退。
- [算子局部加速无法传导到整模] 单 kernel 变快可能被 metadata、同步或其他层抵消。→ P2 只作为候选门槛，P3 必须用整模同模式配对确认。
- [AscendC/CANNBot 版本差异] 本地资料包含 950 目标示例，910B4 支持边界可能不同。→ 所有算子先做 910B4 编译、精度、边界和 msprof 验证。
- [静态资源预算过高] graph、workspace、KV 和量化权重可能挤压并发。→ 启动前做资源计划，记录实际 HBM/主机峰值，超预算配置直接拒绝。
- [Host/NPU 同步隐藏在 binding 或 fallback] 表面上启用 graph，实际仍有同步空洞。→ 采集 graph replay、ACL API、H2D/D2H 和等待时间，性能格标记实际模式。
- [数值差异改变路由] MoE 路由或采样的微小差异会放大后续路径差异。→ 保存首次差异的 logits、token、专家编号和状态，先过精度门禁再测性能。
- [过早引入 Rust] 控制面重构会扩大调试面但不一定减少 NPU 时间。→ Rust 仅作为 P5 条件任务，不作为首轮必做项。

## Migration Plan

1. 在隔离工作区冻结 stock/B0/候选身份和 checkpoint 哈希，复现现有 W8A8 full-resident B0。
2. 记录当前 graph shapes、workspace、KV、CPU 绑核和服务启动参数，建立基线证据目录。
3. 增加 graph、metadata、workspace、fallback 和同步可观测性，不改变默认推理行为。
4. 按 profiling 结果逐个实现热点算子 spike，完成微基准、精度和边界验证。
5. 将通过单算子门禁的候选接入整模，执行同模式 AB/BA、独立确认、反向消融和回滚检查。
6. 只有整模收益稳定后，才创建 C++ runtime seam 或 Rust 控制面实现任务；否则保留已验证的算子优化和负结论。
7. 候选失败或完成后恢复 B0/stock，核对 NPU 空闲、进程退出、服务健康和证据归档。

## Open Questions

- 首轮 profiling 后，MoE dispatch、W8A8 expert GEMM、Attention/KV 写入和 sampling 中的最终优先顺序是什么？该问题不改变本设计，只决定任务执行顺序。
- 910B4 上是否存在足够稳定且可复用的 SuperKernel/CANNBot 编译路径？如果不稳定，保留普通 AscendC 或现有 CANN 算子实现，不改变规格。
- Python 调度、KV metadata 和服务线程开销是否足以支持 Rust 控制面？只有 profiling 证明它们是主路径瓶颈时才进入后续任务。
