# Tasks

## 1. 身份冻结与全驻留基线

- [ ] 1.1 冻结 910B4、CANN、驱动、容器、SGLang checkout、Qwen3.6-35B-A3B W8A8 checkpoint、启动参数和采样参数，并生成身份清单；验证所有哈希可复算且原始 checkpoint 只读。
- [ ] 1.2 按 `0-7,12-31` 绑核规则建立独占实验入口，记录容器和进程实际 CPU affinity；验证运行中不存在逻辑 CPU `8-11` 的实验线程。
- [ ] 1.3 重现 SGLang W8A8 full-resident B0，在 `1K->128`、`8K->1K`、C8/C16 等主矩阵完成预热和至少三轮配对测量；验证输出、实际 graph 模式、HBM 和提交吞吐均有原始证据。
- [ ] 1.4 建立独立 vLLM-Ascend 参照运行入口，只有在模型、权重、资源、采样和统计窗口一致时才纳入比较；验证不一致配置被标记为不可比。
- [ ] 1.5 建立 `experiments/ascend910b/native-fastpath/` 证据目录规范，保存配置快照、日志、trace、设备状态、请求和恢复记录；验证一次完整基线运行可以离线复算。

## 2. 执行形状、资源和回退可观测性

- [ ] 2.1 登记实际可用的 decode batch bucket、图形状、最大序列长度、KV 预算和 workspace 预算；验证每个登记形状都有启动前资源估算和实际占用记录。
- [ ] 2.2 增加 graph capture/replay、eager fallback、ACL 调用、metadata H2D、D2H readback、Host/NPU wait 和错误恢复的运行时计数；验证日志中的实际计数与 profiler 事件一致。
- [ ] 2.3 固定 device metadata 和 slot/page 更新路径，确保普通请求加入、退出和 KV metadata 变化不触发静默整图重建；验证请求生命周期变化时 graph replay 仍使用登记形状或明确报告 fallback。
- [ ] 2.4 建立 workspace、KV、graph、权重、注册内存和主机 RSS 的启动前检查及运行时采集；验证超出预算的配置在执行前拒绝或降级到已登记安全配置。
- [ ] 2.5 为 graph fallback、资源超限、设备错误和候选退出补充恢复测试；验证失败后能回到 B0/stock，并通过健康检查和冻结请求检查。

## 3. 910B4 profiling 与热点选择

- [ ] 3.1 对 B0 主矩阵采集 msprof 和运行时 telemetry，拆分调度、metadata H2D、graph launch、MoE、GEMM、Attention/KV、sampling、readback 和同步等待时间；验证每个主矩阵都有可定位的时间线。
- [ ] 3.2 按占比、重复性、可减少访存/同步和可独立验证性对热点排序；输出前三个候选及淘汰理由，验证候选不是由配置名称或 CUDA 案例直接指定。
- [ ] 3.3 为排名第一的热点建立 910B4 微基准 harness，覆盖真实 dtype、shape、stride、scale、batch、序列长度和边界输入；验证微基准结果可与整模 trace 对齐。
- [ ] 3.4 验证 CANNBot/AscendC 在当前 910B4/CANN 版本上的编译、运行和工具链支持边界；验证不把 Ascend 950 文档示例当作 910B4 通过证据。

## 4. 热点算子 spike 与精度门禁

- [ ] 4.1 实现排名第一热点的 AscendC/CANNBot 或现有 CANN 等价候选，并保留默认路径和显式开关；验证候选在微基准中减少预先登记的 kernel、访存或同步成本。
- [ ] 4.2 对候选补充 W8A8 量化、随机输入、边界 shape、异常 route、空 slot 和跨 batch 的单算子正确性测试；验证输出、scale 处理和状态写入满足基线比较规则。
- [ ] 4.3 将候选接入隔离的单层或单阶段回放，采集实际 route、kernel 时间、HBM 流量和 overlap；验证微基准收益没有被 binding、同步或数据准备成本抵消。
- [ ] 4.4 若 profiling 证明第二或第三热点具有足够收益，按同一流程实现并验证；若没有，记录负结论和原始 trace，不为凑数量新增算子。

## 5. Fast path 整模集成

- [ ] 5.1 将通过精度门禁的热点接入 SGLang 的 full-resident W8A8 执行路径，默认关闭并保留明确的候选身份；验证关闭开关时 B0 输出和性能不发生非预期变化。
- [ ] 5.2 在登记的 decode bucket 中启用候选 graph replay、静态 workspace 和 metadata 更新路径；验证正式运行没有未记录的 eager fallback、动态分配或额外 Host/NPU 同步。
- [ ] 5.3 对候选执行单请求、C4、C8、C16 和主长上下文矩阵，分别核对 token、logits、专家路由、KV/GDN 状态和采样结果；验证首次差异可定位到具体阶段。
- [ ] 5.4 只有当 trace 证明 Python 调度、KV metadata 或缓存控制面占据主要时间时，才设计 C++ runtime seam；验证 seam 的输入输出、生命周期、错误处理和回滚不复制完整服务框架。
- [ ] 5.5 只有当 profiling 证明控制面迁移有收益时，才评估 Rust 调度器或 KV metadata；验证 Rust 候选不会引入额外同步、双份状态或新的不可观测 fallback。

## 6. 独立确认、反向消融与交付

- [ ] 6.1 在不参与调参的独立确认集上执行 AB/BA 交错测量，至少覆盖 `1K->128`、`8K->1K`、C8/C16；验证每格记录提交吞吐、TTFT、TPOT、P95、HBM、RSS、graph 覆盖和 fallback。
- [ ] 6.2 对达到候选门槛的方案逐项关闭可选优化，复测相同确认集并输出边际贡献；验证不能把成组依赖的收益归因给单个开关。
- [ ] 6.3 按规格检查首轮晋级门槛：至少两个主矩阵格达到 B0 的 `1.15x` 提交吞吐，其他主矩阵格无超过 `5%` 的吞吐回退；验证未达标方案只保留为诊断或容量结论。
- [ ] 6.4 进行 OOM、设备错误、服务中断和候选回滚演练；验证 stock/B0 恢复、NPU 空闲、进程退出、健康检查和冻结请求均通过。
- [ ] 6.5 交付原始证据索引、身份清单、trace 分析、算子报告、精度报告、性能矩阵、消融结论、负结果和后续 change 建议；验证文档中的每个性能数字都能指向原始证据。

## Workflow follow-up

- 评审 `proposal.md`、`design.md`、`specs/native-910b4-fastpath/spec.md` 和本任务清单。
- 通过评审后使用 `openspec apply --change "native-fastpath-ascend910b4"` 执行实现任务。
- 所有任务完成并确认没有未归档证据后，再归档该 change 并复核生成的持久 spec。
