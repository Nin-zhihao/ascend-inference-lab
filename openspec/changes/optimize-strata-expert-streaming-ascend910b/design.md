# Design

## Context

依赖 `strata-expert-cache-ascend910b` 已验证的 W8A8 同步候选、E4 诊断和 [首轮验收设计](../strata-expert-cache-ascend910b/design.md)。前轮仍为 22/31；本变更不以其归档或正式性能通过为开发前置，也不把本轮实验自动记为前轮完成。首轮归档造成路径变化时，保留本轮冻结的验收副本及来源哈希。

[E4](../../../experiments/ascend910b/E4.md) 的固定 KV C8 短诊断中，W8A8 原版为 41.37 输出 token/s，128 槽旧预取为 14.66 token/s。该候选的追踪记录 90.47 GiB 全层回退 H2D、4.254 秒累计 decode 槽位 H2D、1114 次预测仅 56 次有用。追踪区间可重叠，不相加解释端到端；短诊断不构成 G3。更多数据和上游参考见 [优化调研](../../../experiments/ascend910b/OPTIMIZATION-PLAN-20261117.md)。

## Goals / Non-Goals

**Goals:** 在固定 0.30 环境对账真实搬运字节和时间，优先验证 W4A8 与精确按需拷贝；用可隔离的开关逐项评估预取和分组，并维持原始路由与一次归并语义。

**Non-Goals:** 不改变模型选择的专家或 KV 语义；不升级依赖、不直接合入外部 PR，不新增算子或重新实现 MTP。更大模型另立范围。

## Decisions

### A. 先冻结局部诊断与原生量化门禁

- 固定原镜像摘要、引擎与 Strata SHA、CANN/torch-npu、设备和旧候选源归档。复跑 W8 原版和旧候选；固定 C8 1024/32 重现前轮，再按 C1/C4/C8/C16、冷/热及同/混合领域采样。追踪每层真实专家集合、重复字节、提交次数和 DMA 排队/传输/等待；事件关联 layer/step/request。用实测 NUMA locality、分块大小 256 KiB–32 MiB 比较同步与异步 H2D、持续带宽及真实重叠，区分 H2D/D2D 与 demand/speculative 流量。追踪与无 profiler 性能运行分离。
- 首选同源 Qwen3.6-35B-A3B 的可溯源普通 W4A8。此前调研未得到可用公开权重；若仍缺失，经资源预检后使用固定 BF16 revision 与可审计 ModelSlim recipe，验证路由专家 per-channel 对称 INT4、激活动态 INT8、分片哈希、覆盖和非目标参数变更。禁止用 W8 再量化、MXFP 或其他模型替代。若资源或权重不足，W4 标 NOT_RUN 并继续 W8。
- 当前 `quantization/methods/w4a8/w4a8.py` 的原生后处理是布局权威。先在真实 H2048/I512 形状上验证 GMM1/SwiGLU/动态量化/GMM2 的实际调用与误差，覆盖 NZ 或经证实的 ND、空组和非连续 ID。确认原镜像二进制与物理字节后，才允许启动 W4 原版 `B0-W4`，执行 C1/C8 与独立量化质量评估。声明质量收益前先冻结跨量化质量评估条件；不能替代同 checkpoint G1。模型或算子可尝试但失败时记录 FAIL，未执行标 NOT_RUN。

### B. 按依赖逐步优化

1. **量化适配。** 当前 `expert_offload/storage.py` 与 `binding.py` 依赖 W8 字段和 `QuantType.W8A8`。在 ModelSlim 绑定处按已验证 scheme 选择独立适配器，声明后处理 native layout、物理字节/步长/填充及所有需要的 weight、scale、scale bias 等字段；明确 offset 是否被使用。分块准备 CPU 源和 staging，不先在 HBM 放全模型专家。沿整条 H2D 保持 INT4 打包，原生 GMM 读原布局；同一物理字节用 NPU 往返验证。W8 继续原有路径。
2. **精确补载。** 先在 W8 建立预测关闭的独立对照，再使用真实 Top-K 生成唯一需求集。`binding.py` 中先改共享全层池的写入策略：按 layer/epoch 标记有效性，已就绪驻留权重复用或在净收益成立时 D2D，首选只补实际 miss。原生 dispatch/一次 combine 保持；布局或路径不能安全走稀疏补载时，记录并走原精确全层回退。缓存槽位禁止淘汰当前步仍有消费者的专家；只在整个专家字段拷贝完成后发布映射。按同镜像验证的方式合并提交，异步 H2D 通过 copy-ready / compute-consumed 双事件控制生命周期。批量 API 须先验证本机支持；否则复用预分配 buffer 和有限次异步提交，不能将 NZ 当作 ND。
3. **按证据启用分组。** 若按需补载后追踪仍显示关键路径受整层准备阻塞，将当前层分成 ready 组和 cold 组，用有界双缓冲让下一组拷贝与前组 GMM 重叠。把每组输出写回原 dispatch 行位置，最后统一 combine，避免分组改变归并顺序；非法布局或容量进入精确回退。长 prefill 可能触及全部专家，收益须来自减少重复传输或等待。若额外 GMM、scatter、事件或 D2D 抵销收益，保留小改动。
4. **策略筛选。** 对冻结真实路由做 LRU、LFU-decay、固定热集和 Belady 上界回放，保护本批工作集，按 H2D 字节而非只按命中率排名，调参/筛选/验证数据隔离；仅实测胜过 LRU 才替换。旧最小淘汰 ID 预测仅用于历史对照；下一层 router lookahead 从上一层输入做推测，先 shadow 不搬数据，记录 router 成本、命中与按时就绪机会。之后才试有界异步预取、字节及在途配额、真实需求优先、过期取消、低收益滞回和复探。仅在与同配置无预取版本的配对结果有净收益且无尾延迟回退时保留。

Strata RouteGate、ready-first 和 RouterLookahead 提供算法参考；交换轮转在现有不可变 CPU 全量权重、不做淘汰 D2H 的路径中无对应收益。外部 PR 只用于审查思路，不作为依赖或合入项；尤其不将 950/MXFP 或多卡融合 MC2 方案移植到 910B/TP1。

### C. ACL 图与 MTP 兼容性及性能分解

首轮 E3/E4 原版和候选用 `--enforce-eager` 且 MTP 关闭。另有 E1 原版 `FULL_AND_PIECEWISE` 对照，capture sizes 1–16，日志确认 ACL graph replay，但 `speculative_config=None`；首轮没有候选图模式或图与 MTP 同开结果。首轮图设置只作参考，不能照搬为 MTP capture sizes。

1. 先对每个纳入正式复验的 checkpoint 核验可用的原生 MTP 权重、层数、量化和实际 runner 路径。原版先测 eager／图模式 × MTP 关／开。优先筛 MTP2，MTP1 作兼容性及性能对照。MTP 深度、runner、图覆盖参数在筛选后冻结；按实际 draft/verify token shape 选择 capture sizes，覆盖 C4/C8/C16 和 padding，确认有实质 replay 与 accepted draft tokens。若原版组合本身不可用，记录缺失项与复现证据，不以其他 checkpoint 冒充。
2. 先保留 eager 精确卸载作诊断基线，再适配候选图及 MTP。当前配置主动拒绝二者，且 MoE 内有路由 D2H、主机查表及 stream 同步。不得仅解除 guard；先验证 piecewise 边界能让按需补载在 replay 外执行，捕获段只引用固定地址、固定或已覆盖形状和已就绪张量。尤其验证跨 replay 专家集合变化仍重新装载，不复用捕获时路由或旧槽。只有相同条件下 FULL 路径通过实际精度与 replay 检查才纳入筛选。
3. MTP 校验覆盖全接受、部分接受、拒绝、不同请求混批及预填充混合场景。校验真实路由、输出与 verify 后 KV/混合状态回滚，分开统计 draft/verify 的专家需求和搬运；用同 checkpoint、同解码设置的原版跑正确性、固定 KV 和稳定性检查。确认 graph allocations、draft 权重和 verify 临时开销入账。若只支持部分组合，明确拒绝未支持的显式启用组合，不以 eager 回退冒充图模式。
4. 筛选期报四种组合各自的 C4/C8/C16 吞吐及 P95 TTFT/TPOT/E2E，并报告 capture/replay、eager 回退比例、draft 提议/接受 token、图内存与真实 decode 并发。同开是必测主目标，并不预设一定最快。正式复验对同开候选做同模式同 checkpoint 配对，同时保留首轮 G6 的原版图覆盖对照；如最佳合规原版来自另一模式，另列最佳对最佳并限定结论。不能跑通同开时标 FAIL/NOT_RUN，已跑通其他模式仍可按其范围报告，不能称同开已验收。

#### 图捕捉按实际 decode 批生成

对固定预测深度 `K` 的 **uniform target verify**，每条序列的 query 长度为 `K+1`，ACL capture size 的单位是该批 token 总数。以该轮允许的最大实际 decode 批 `N` 生成显式列表 `[(K+1)*n for n in range(1,N+1)]`，中间档不能只用 C4/C8/C16 三个压测点代替。例：

| 最大 decode 批 | MTP2 (`K=2`) 的显式捕捉值 |
| --- | --- |
| 4 | `[3,6,9,12]` |
| 8 | `[3,6,9,12,15,18,21,24]` |
| 16 | `[3,6,9,12,15,18,21,24,27,30,33,36,39,42,45,48]` |

MTP1 对应 `2,4,…,2N`；MTP 关闭对应 `1,2,…,N`。容量测试扩到 C24/C32 时按实际服务上限重新生成，MTP2 最大分别为 72/96；不能沿用 C16 配置后声称覆盖。`N` 以 scheduler/runner 的实际序列批上限为准，压测客户端并发和挂起请求数不能代入。若 C4/C8/C16 共用一个最大 16 的服务进程，直接用 1–16 全表。固定深度基线不启用 `num_speculative_tokens_per_batch_size`；日后启用动态深度须另测每种有效形状。

`max_num_batched_tokens` 必须容纳目标档实际校验 token 数；如显式设置 `max_cudagraph_capture_size`，与列表最大值对齐。固定版本 `platform.py:1521–1546` 的 `min(max_num_seqs * (1+K),512)` 是未显式设置时的默认**上限**，不代表每档都生成；推测图管理器可按 query 长度对齐实际 token 数。记录请求列表、引擎最终有效列表、实际捕捉 descriptor 和 replay batch（batch type、真实序列数、query 长度、实际/补齐 token 数和模式），逐个检查 target verify 的 `n=1..N`。用可控负载覆盖中间档，按工作负载分报精确回放、补齐回放和 eager 回退。仅在筛选期允许因资源收缩表；必须重新确认有效上限和缺档，不能把漏掉的档位计入全覆盖。

#### ACL 图、draft 图与目标模型的支持条件

- **捕捉模式与回退**：原版先试 `FULL_DECODE_ONLY`，重点覆盖 uniform decode；需要覆盖 mixed/prefill 时另筛 `FULL_AND_PIECEWISE`。候选先做可保持动态专家换槽的分段边界，再按证据测试 decode-only FULL。注意 attention/backend 可能自动降档；图模式也可能改变编译优化（如支持时 FULL/FULL_DECODE_ONLY 默认启用 Npugraph_ex）。保存请求和最终模式、backend、编译选项。混合 prefill、draft 初始 prefill 和后续单步 draft decode 有不同形状；`(K+1)*n` 表只承诺 target uniform verify，不宣称这些路径也覆盖。
- **主模型与 draft 分开观测**：全局 `--enforce-eager` 和 `speculative_config.enforce_eager` 分开记录；后者为 `true` 时 MRV2 的 autoregressive speculator 将自身图模式设为 `NONE`。停用 draft padding 可能引入变长批且依赖 backend，本轮保持 `disable_padded_drafter_batch=false`，仍需测拒绝、短尾及 mixed。分别保存 target verify、draft prefill/draft decode 的 capture、replay、eager 次数与原因。`target 图 + draft eager + MTP` 单列，不得标成 target/draft 都图化。MTP verify 结果以实际接受并提交的输出 token 计吞吐，不能用提议 token。
- **模型/硬件门禁**：固定镜像的 MRV2 有 Ascend MTP 实现，但不是 910B/TP1/Qwen3.6/<量化> 组合的通过凭证。核对实际归一化的 MTP 方法、checkpoint 内 MTP 参数与量化、draft/target attention 与 GDN/causal conv 路径。仓内 Qwen3.6 A3 配方是跨硬件参考。首轮日志已有 `causal_conv1d_update_npu` 导入失败回退 PyTorch，并提示 decode FULL 捕捉可能受同步阻塞；复现先分离 eager、仅图、仅 MTP、联合四档，定位到实际 backend 和算子，不把启动参数当作支持证据。
- **资源与失败分类**：记录 capture 期间 HBM 峰值和最终图池、stream 等开销；遇 `207008` 且伴 stream resource 诊断时，先用小隔离档复现，再比较 `FULL_DECODE_ONLY` 与分段方案；如不能保持目标档覆盖，标记受阻。固定版本内不以升级 CANN/HDK 绕过；出现 hang/卡错立即终止并保留诊断和恢复证据。

参考：[vLLM 图调度与 uniform decode](https://docs.vllm.ai/en/latest/design/cuda_graphs/)、[Ascend ACL 图模式及资源排查](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html)、[Ascend 推测解码配置](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/speculative_decoding.html)。在线滚动文档用于解释机制；版本判定以固定 `c09d3e20b9c45c80b34ae3781440d90904a44023` 中 `platform.py`、`worker/v2/spec_decode/autoregressive/{aclgraph,speculator}.py`、本机日志和回放为准。

### D. 冻结配置再复验

| 对照 | 归因 |
| --- | --- |
| `B0-W8` → `B0-W4` | 跨量化带来的质量、显存与性能差异 |
| 各自 `B0` → 同 checkpoint 选定候选 | 各量化内精确卸载收益及 G0–G6 |
| 同一候选无预测 → 有预测 | 预取增量，槽数、预算以及配置相同 |
| 旧 W8 候选 → 新 W8 候选 | 按需搬运相对首轮的改善，不能替代原版对照 |

先做冻结候选的 G0/G1，再验证相同请求下 M1 实际 KV 及混合状态分配完全一致。筛选 64/128/192，W4 可按实测字节加入 96/112；全层池、padding、双缓冲、pinned、reserved 以及稳定期动态峰值全部入账。最后按首轮 M1 三轮、M2 30 格及主格三轮 AB/BA、G4 延迟包络与容量边界、G5 稳定性、G6 图覆盖原版复测。C4 是锚点，四个主格为 C8/C16 × 8K/16K 输入与 1K 输出。G2 必须同时达到 20% 和 8 GiB。各门槛数值沿用首轮冻结版本。本轮按下述口径 A 判定整体收益。

### 口径 A：同一候选的两项配对实验（2026-12-04 确认）

正式复验前冻结候选源码与 overlay 哈希、W4 checkpoint、槽数、回退/预取策略、执行模式、图与 MTP 参数及请求集。M1 和 M2 使用这份候选，与同机同权重、同模式全驻留原版配对。两种实验仅按协议调整 KV 预算。若修改候选，重新冻结并重跑受影响的配对，禁止拼接两个候选的最优数字。

| 实验 | 控制变量与测量 | 通过条件 |
|---|---|---|
| M1 显存 | 双方实际 KV 和混合状态池的字节、布局、dtype、block 一致。请求期间设备 HBM 峰值减去本轮空载 HBM 和实际 KV/混合状态池字节，即净非 KV 运行峰值。记录采样周期、allocator 峰值以及启动、就绪、运行三种口径。 | 相对原版的净峰值降幅 ≥20%，绝对降幅 ≥8 GiB，两项同时达到 G2。 |
| M2 吞吐 | 双方固定相同整卡 HBM 上限，允许把余量配给 KV。报告实际整卡峰值、KV blocks、抢占和 decode 批大小，并按正式样本的已提交输出 token 计吞吐。 | 四个预设主格中至少两格吞吐提升 ≥10%，含至少一个 C8；这些格的 P95 TTFT、TPOT、E2E 各 ≤原版的 1.05 倍。其余主格吞吐 ≥0.90 倍且三项 P95 各 ≤1.10 倍。同领域与混合领域分开统计，以混合领域判定 G3。 |

本轮整体通过公式为 **G0 ∧ G1 ∧ G2 ∧ G3 ∧ G5 ∧ G6**。G4 容量单列，即使通过也不能替代 G3。M2 可以使用全部 HBM 预算；报告必须同时展示提速时的实测整卡峰值。G6 以调好图覆盖的原版复测吞吐，并另报最佳合规配置对最佳合规配置；只通过 eager 同模式对照时，结论限于 eager。

### 正式复验前的回退归因

在新机 910B4-1 上以冻结的 112 槽 W4 候选作为诊断起点。1024/32 短档中，C4 文本一致 1/4；C8 相邻累计计数相减得到需求 H2D 41.09 GiB，其中回退池 37.59 GiB（91.5%），回退池拷贝 27,036 次。短档没有固定每步组批，流量计数也没有给出未被计算隐藏的等待时间。证据见[新机验证报告](../../../experiments/ascend910b/migration-20261203/VALIDATION-REPORT-20261204.json)及其 `evidence_root` 下的 `candidate-eager/c{4,8}-offload.json`。

1. **C4 首分歧。** 重复原版自比、候选自比，再对同一请求按相同 token 前缀、位置、批内行序和 prefill 切分回放。保存首个分歧步的 logits、每层有序 Top-K/权重、槽逻辑回译、MoE 输出和 KV/GDN 状态。无法对齐调度时，单列未归因项。
2. **C8 回退池。** 按 prefill、mixed、decode 对账每层所需的唯一专家、实际 H2D 字节和调用数。在提交前读取同层已就绪槽的映射，计算可复用物理字节占回退所需字节的比例。用主机时间和设备事件区分路由回读、规划、staging、DMA、等待、GMM 与 combine；用端到端墙钟核对重叠区间。
3. **按证据单变量试验。** 可复用字节多且 H2D 等待显著时，对照“已驻留行 D2D、缺行 H2D”；提交开销主导时，对照批量连续行/字段；路由回读主导时，试验设备端命中规划与唯一 miss 回传。若主要受大块 DMA 限制，先回放等总字节的逐层预算。每项交付同 trace 的字节、等待、输出和峰值差分；核验物理布局、单次贡献、跨层失效、在途重用及失败回退。只在独立筛选集复现净收益且正确性回归通过时冻结新候选。

## Risks / Trade-offs

- [W4 全驻留基线已显著减少可卸载字节] → 将全驻留收益单列；若槽位与回退池仍吃掉 G2 空间，接受 W4 卸载未达标，不能以 W8 全驻留替代对照。
- [分组改变计算形状产生数值偏差] → 先逐层及同前缀 logits 复验，再跑正式矩阵；超出首轮 G0/G1 门槛则退回最近通过配置。
- [异步传输与路由预测抢占真实需求] → 设请求优先级、事件与在途上限；不读取未完成数据，负收益版本不进入正式复验。

## Migration Plan

只在获授权的服务窗口运行隔离容器，保留原服务容器、端口及哈希；当前只准备规划。启动候选前记录生产可用性，正常完成或异常均停止候选和归属实验的客户端，恢复原服务并校验 health/models、冻结功能请求和原配置/分片哈希。未获得完整恢复证据不得判定 G5 通过。
