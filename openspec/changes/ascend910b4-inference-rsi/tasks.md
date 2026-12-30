# Tasks

## 1. 实验合同与证据模型

- [x] 1.1 定义并实现版本化的目标 manifest、candidate、run、decision 和 knowledge 记录格式；用有效、缺字段和身份漂移样例验证解析与拒绝结果。
- [x] 1.2 将现有 benchmark、audit、freeze 和 profiling 入口包装为只读 adapter；验证归一化指标与原始脚本输出一致，并记录输入/输出 schema。
- [x] 1.3 建立按任务和 run ID 归档的证据目录与脱敏规则；验证基线、候选、负结果和停止结果均可关联恢复，且凭据不会进入归档。

## 2. 目标探测与受限设备执行

- [x] 2.1 实现 910B worker 的运行时指纹采集，分别记录设备架构、驱动、固件、宿主机与容器 CANN/OPP、镜像和源码身份；用真实环境与注入漂移 fixture 验证正式运行门禁。
- [x] 2.2 实现 allowlist runner 和本地 dry-run runner；验证 Agent 只能提交登记命令与允许路径，不能传递任意远端 shell 命令或读取 runner 凭据。
- [x] 2.3 实现单设备 lease、CPU affinity 实测校验、NPU 健康/温度监控和保护停止；用模拟健康异常、温度保护线、亲和性漂移和设备错误验证停止队列且不自动重试。
- [x] 2.4 为 runner 与设备保护编写操作说明和恢复检查单；验证记录的命令、环境身份和停止证据足以复现一次 dry-run 与一次受保护停止。

## 3. CANNBot 与 910B 诊断

- [x] 3.1 探测目标环境可用的 CANNBot workflow/provider 接口并实现版本化 provider adapter；用 mock provider 和目标环境探针验证支持、不可用、超时及不支持架构时均返回明确状态。
- [x] 3.2 实现面向 graph/fallback、Host-NPU 同步、metadata 搬运、MoE、GEMM、Attention/KV、MTE/Vector/Cube 与内存压力的诊断映射；用固定 trace fixtures 验证建议带证据引用、假设和缺失观测。
- [x] 3.3 实现候选计划 schema、文件路径 allowlist 和 protected asset 哈希检查；用越权 patch fixture 验证评测器、输入、阈值和保护策略改动在构建前被拒绝。
- [x] 3.4 记录 CANNBot workflow identity、候选提示上下文和知识来源；验证 910B4 验证结果与 910C/950 参考资料被明确区分。

## 4. 推理服务和 profiling 适配

- [x] 4.1 实现 SGLang 首要 service adapter，接入现有启动、健康检查、固定负载基准和停止入口；用冻结基线验证归一化 TTFT、TPOT、端到端延迟、提交吞吐和错误数与现有 harness 一致。
- [x] 4.2 定义 vLLM-Ascend adapter contract 并实现独立的身份、健康、正确性和指标映射；用 vLLM-Ascend 固定样例验证字段映射，且确认 SGLang/vLLM 不同模式的结果不会被合并裁决。
- [x] 4.3 接入 msprof/运行时 trace 摘要和 graph、ACL、metadata transfer、host wait 计数；用已有 profile fixture 验证诊断结果可回链到原始时间线与运行标识。
- [x] 4.4 为服务 adapter 与指标映射补充配置说明和失败排查文档；验证每种缺失或不支持指标都会标记为不可比较而非填入默认值。

## 5. 受控候选迭代与裁决

- [x] 5.1 实现 iteration 状态机、预算、停止原因和可恢复状态；用成功、构建失败、正确性失败、超预算、用户取消及保护停止场景验证状态迁移。
- [x] 5.2 实现隔离候选空间和精确 diff 捕获；验证候选修改不会进入冻结基线，拒绝候选后可无损恢复，并且无自动 commit/merge/deploy。
- [x] 5.3 实现构建和冻结正确性门禁；用编译失败、输出差异、token/logit/路由/状态差异样例验证性能 runner 不会被调用。
- [x] 5.4 实现同合同配对 AB/BA 测量、原始样本保留、噪声门槛、逐场景回退和独立确认裁决；用稳定提升、噪声内变化和单场景回退数据验证接受/拒绝结果。
- [x] 5.5 实现“候选通过后仅进入下一轮或待人工评审”的晋级输出；验证所有晋级结果包含 diff、证据 bundle、统计理由和目标 fastpath change 的验收合同引用。

## 6. 知识回流与端到端验证

- [x] 6.1 实现已验证、已证伪和未验证知识的追加记录及适用条件过滤；用跨硬件版本和跨服务栈 fixture 验证不适用经验不会作为已验证结论注入 Agent。
- [x] 6.2 完成无 NPU 的端到端 dry-run，覆盖基线、诊断、候选生成、越权拒绝、门禁、裁决和归档；验证可从保存状态恢复并得到同一确定性裁决。
- [x] 6.3 在 910B4 上执行一次有预算上限的 SGLang smoke iteration；验证环境冻结、正确性门禁、设备独占、保护监控、证据闭环和人工晋级边界。
- [x] 6.4 编写控制器运行手册、CANNBot 配置说明和证据目录说明；验证新操作者可按文档完成 dry-run、受控 smoke 和停止后的恢复检查。

## Workflow follow-up

- 评审并通过本 change 后，使用 `openspec apply --change "ascend910b4-inference-rsi"` 开始实现。
- 完成实现并复核证据后，再归档 change；归档前检查未验证知识、负结果和设备保护记录均已保留。
