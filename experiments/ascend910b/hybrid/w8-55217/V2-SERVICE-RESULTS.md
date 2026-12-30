# W8 服务验收记录（2026-12-11，中间结果）

目前没有同一候选同时达到 G2 和 G3。下表的吞吐来自 1024 输入、128 输出、C4/C8/C16 的无 logits 探针快筛。eager 三行同一次阶梯；Graph 三行为另一次独立 C8 同模式比较。净非 KV/GDN HBM 来自有序 8×64 配对。缺测格不得代入 0；同一行跨实验的内存和吞吐分别保留来源。

| 服务配置 | C4 | C8 | C16 | 同模式 C8 相对 B0 | 净非 KV/GDN HBM | 主机 RSS |
|---|---:|---:|---:|---:|---:|---:|
| B0 eager | 34.78 | 104.79 | 177.20 | 100% | 37.69 GiB | 14.92–14.93 GiB |
| 同步分页 eager，128 槽 | 6.77 | 10.30 | 12.84 | 9.82% | 24.30 GiB | 43.67–43.75 GiB |
| 环形缓冲 eager，128 槽 | 11.32 | 18.00 | 24.18 | 17.18% | 未作三轮 G2 | 44.35 GiB（另次 C8） |
| B0 graph | 待配对 | 180.24 | 待配对 | 100% | 37.89 GiB | 14.98–15.00 GiB（G2 窗口） |
| Mapped graph，6,400 槽 | 待测 | 22.13 | 待测 | 12.28% | 未作三轮 G2 | 41.89 GiB |
| Gather graph，6,400 槽 | 待配对 | 69.24 | 待配对 | 38.42% | 29.48 GiB，G2 通过 | 35.50–37.73 GiB（G2 窗口）；41.83 GiB（C8 快筛） |
| 校准 CPU INT8 eager | watchdog，0/30 | 未执行 | 未执行 | — | 未作三轮 G2 | 未取得有效服务窗口 |
| 校准 CPU/NPU H1 eager | 待验证 | 待验证 | 待验证 | — | 未作三轮 G2 | 未取得可比窗口 |
| 动态混合 | 未晋级 | 未晋级 | 未晋级 | — | 未测 | 未测 |

RSS 为同窗口各进程求和，可能重复计共享页。Gather 图的 C8 整卡采样峰值为 44,247 MiB，含 KV/GDN。原始图文协议在 K、校准 H1 以及 mapped/gather 图分页的 G1 运行中均与各自 B0 一样为 0/100；协议下降 0 个百分点。单层 CPU VNNI 对 AVX2 为 1.29×（690 对 891 微秒），耗时包括两次投影和量化。仅用该结果无法推断整模改善。早期 H1 对串行 H0 的固定层回放在 C8/C16 分别为 1.11×、1.05×；该组镜像与校准 H 不同。

正式 30 格、G4 容量、G5 与 G6 继续分别记录。vLLM-Ascend 0.30.0 镜像在读取权重前的模型检查子进程失败，栈落在 Triton `get_arch()` → `aclrtGetSocName()`；未产生跨引擎吞吐。Flash 六字段 W8 条件推算需要 258.50 GiB 全专家存储，32 槽约 32.31 GiB 卡上专家和 226.19 GiB 冷权重，未含共享层、图池和 KV/GDN。此数用于推算主机和板卡预算。

[实测阶梯](evidence/v2-c8-ladder-20261210/report.json) · [C8 Graph 三臂及 P95](evidence/v2-dec11-qualification/gather-graph.SVViTe/summary.json) · [Gather 资源采样](evidence/v2-dec11-qualification/graph-gather-c8-resources.json) · [正式 G2](evidence/g2-series.pKdi7x/result.json) · [CPU 单层](evidence/expert-time.log) · [完整验证记录](V2-STATUS.md) · [Flash 容量假设](evidence/flash-w8-projection.json)。

按冻结保留路由，6,400 槽的 LRU 在 C8/C16 平均每个 decode 步需要 265.34/383.36 MiB。以一次已测 gather 的 9.31 GB/s 有效载荷速率作条件推算，若要达到短格 Graph B0 C8 的 1.10 倍（198.26 tok/s），单是 C8 的权重流量就需要 6.90 GB/s。以该测量速率，每步约 29.9 ms 用于换入，40.35 ms 的目标步时仅剩约 10.5 ms 给其他串行工作。这里对照的是不同 trace；该预算用于判断应优先量 prefill、暴露的等待还是 miss 字节，不能把 10.5 ms 解释为本机已经测出的计算时间。[输入、公式及分档结果](evidence/v2-dec11-qualification/transfer-budget.json)。

从同一批原始请求复算，剔开首批 8 条后，其余 32 条的中位 TTFT 从 B0 的 0.628 秒增至 gather 的 6.898 秒，首 token 至末 token 从 2.388 秒增至 4.913 秒。两边分别有 4,064 个单 token 到达间隔，中位为 18.82 和 35.32 ms。吞吐差在首批之后仍然存在，而且首 token 前后都有变慢；客户端观测包含排队，需用服务时间线拆分。[请求级配对及口径](evidence/v2-dec11-qualification/graph-c8-client-intervals.json)。

### 按 V2 研发门槛复核

| 比较项 | 当前可复算值 | 筛选目标 | 适用范围 |
|---|---:|---:|---|
| CPU INT8 / 同源浮点 | 1.386× | ≥1.50× | 同一专家、8 token，含激活量化；FP32 使用反量化的同源 W8，未达到目标 |
| AVX-VNNI / AVX2 | 1.293× | ≥1.15× | 同一 P 核、单专家、热缓存，满足该项 |
| 分组 / 未分组（均缓存权重） | 1.568× | ≥1.15× | 同一专家、8 token；单 P 核的 13 专家实路由另测 1.19× |
| Graph 分页 / 同后端 eager 分页 | C8 两对 2.765×、2.812× | ≥1.50× | 启动至测量的原配置达到目标；两组 eager 均在测量窗口内生成 10 个 Triton 二进制，纯图收益待等缓存复测 |
| 异构并行 / 串行 | 校准 C8 1.072×、C16 1.081× | ≥1.20× | 同一放置与原生合并，每档三条真实路由、每臂 100 次，按各路由 P50 之和计算 |
| 动态选择 / 最佳固定策略 | C8 0.428×、C16 0.449× | ≥1.05× | 冻结开销表、各 30 个保留状态；测得策略未晋级 |
| 全命中额外开销 | Graph C8 +3.80%、C16 +24.64% | ≤5% | 冻结候选同一进程中第 20 层两条固定路由，C8 达标、C16 超限；eager 分别 +164.26%、+239.47% |

[CPU 同源浮点、缓存及多 token 消融](evidence/k-w8-build.ppVDtT/cost-ablation.json) · [AVX2/VNNI](evidence/expert-time.log) · [异构区间测量](evidence/hybrid-timings.json) · [冻结策略分数](evidence/service-cost.GOjrWV/frozen/heldout.json)。

**校准 H1 eager 正式 G1 已通过。** 镜像 `76ead107a660`、40 层、128 槽、CPU 冷路由、原生联合合并，对同模式 B0 完成 200 文本和 100 图文，各 32 步。9,600/9,600 原始 Top1 一致，最大绝对误差 0，无非有限值或超差值。100 条图文另做自由生成，原文逐条相同；严格协议均为 0/100，剥除代码围栏后诊断均为 100/100。镜像资格与 `2143060049f8` 新 H0/H2 实验区分；纯 K 的 0/30 watchdog 结果也不计入 H1。[成对验证](evidence/v2-dec11-qualification/h-cal-formal.BW9Auo/paired-verification.json) · [逐条原文与原始 logits 审计](evidence/v2-dec11-qualification/h-cal-formal.BW9Auo/free-output-audit.json) · [运行身份](evidence/v2-dec11-qualification/g1-candidate.uOh01n/container.json)。

**长输入首次快筛。** 同一全驻留 Graph 进程，8192 输入、1024 输出：C8 完成 40/40、写回 40,960 tokens，291.78 tok/s，P95 TTFT 12.40 s、TPOT 24.88 ms、E2E 35.12 s，实际 5,120 次 C8 图重放。C16 客户端完成 80/80，但设备记录 5,120 次 15 行、1,023 次 5 行，未观察到 16 行。该配置中的 417.07 tok/s 只描述这批请求，不作 C16 验收数据。候选尚无这一格配对。已安排在两臂同时将 prefill 分块从 4096 调至 16384，保留相同 checkpoint、517,504 KV 预算、16 个请求槽和 1–16 捕获桶，优先测试 C16。旧 C8 不混入新配置。功耗探针启动迟于本轮首格，8K/C8 能效缺测。[原始格与启动清单](evidence/v2-dec11-qualification/graph-primary-pair.tESz0V/)。

**低多样性 prefill gather 上板。** 对固定第 0 层、32 个 token、256 条路由，分别构造 16/64/128 个唯一专家，每臂先预热 10 次、再计时 100 次。同步分页与 gather 的 P50 分别为 21.19→6.77、86.90→23.41、182.57→45.80 ms。三档各次均与全驻留 native 输出逐位相同，首末两轮还检查了六字段实际槽字节、页表归属、固定地址和随后 decode 图重放。结果只适用于受控低多样性 prefill；此前高多样性保留 trace 的末次 prefill 不进入这个分支。[每臂原始 100 次耗时](evidence/v2-dec11-qualification/small-gather-layers.QbSp5L/rows.jsonl)。

6400 槽 gather graph 的第一对受控 G2 已完成。两臂各 66 次前向，调度及 8 条请求的全部 512 个提交 token 一致；同 KV/GDN 下净非 KV/GDN HBM 减少 **8.412 GiB（22.20%）**。此为 AB 第一对，正式 G2 要等 BA 和第二次 AB 完成再合并。[资源复算](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/first-resource-pair.json) · [调度及输出核验](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/contrast-1.json)。

**6400 槽 Graph gather 正式通过 G2**（4K prefill 分块、517504-token KV、16 个 GDN 请求槽、MTP 关闭）。AB/BA/AB 六个独立服务进程三轮净非 KV/GDN HBM 分别节省 8.4121、8.4092、8.4092 GiB，降幅 22.202%、22.196%、22.196%，均越过双门槛。每个进程均生成相同的 512 tokens 和 66 条前向记录；已在 Windows 从压缩归档验证 94 个文件哈希并独立重算报告，三轮结果逐项一致。16K 分块的后续 C16 对照若晋级，将重新做同配置 G2。G3 吞吐门禁仍未通过。[三轮资源结果](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/result.json) · [原始文件、指纹及核验脚本](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/graph-g2-audit.tgz)。

**校准 K 与已通过 G1 的设备分页在同一进程、同一 128 槽布局下完成对照。** 60 条冻结 C8/C16 调参及保留路由，每条、每臂 10 次预热、100 次交错计时，恢复相同初始热集合的工作在计时窗外。1–25 个唯一冷专家、2–99 条冷路由；首末两次的输出对固定原生参照最大绝对差为 0。CPU 冷组 + NPU 热组在 60 条上均慢于 mapped eager，也均慢于 mapped graph。保留集 C8/C16，相对同为 eager 的中位速度比分别为 0.496/0.480，相对 graph 分别为 0.456/0.455。已计入实际 CPU/NPU 热冷并行与同步，在已测范围没有观察到 CPU 获胜的交点。保留分页作为这组输入上的固定选择；未测输入不外推。[完整计时和审计](evidence/v2-dec11-qualification/calibrated-cost-pair.4Wif2U/crossover.json) · [分界图](evidence/v2-dec11-qualification/calibrated-cost-pair.4Wif2U/crossover.png)。

**G4 容量扫描的延迟门槛已冻结。** 全驻留 eager 三次独立启动，8K 输入、1K 输出、C4，每轮 30 项全部完成。每轮实际 7,168 个四行 decode 步，尾批另外有 1,024 个两行步，未记录请求回收。逐请求复算 P95 后，按三轮中位数乘 1.10 得到 TTFT 11.237 秒、TPOT 115.576 毫秒、E2E 129.398 秒。相同启动参数请求 517,504 个 KV token，实际三轮分别获配 491,776、491,648、491,776；GDN 均为 32 槽。G4 按相同整卡资源及冻结延迟上限扫描，并单列每个进程的实际池容量。两臂的最大可服务并发仍待实测。[逐请求及设备日志归档](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/anchors.tar.gz) · [逐轮复算](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/anchor-audit.json)。

**冷热分层与 prefill 的取舍。** 固定 6,400 槽，只用 tune-C8/C16 的真实 prefill 与 72 步 decode 换入行数选择每层容量。原方案有 4 个全驻留层，新方案选出 8 个，其余层保留每层至少 128 槽。独立保留路由上，C8 的 prefill 换入行数从 8,201 降为 7,291，但 decode 从 6,331 升为 6,673。C16 分别为 8,452→7,527 和 9,147→9,901。计入两阶段，六字段载荷仅减少 3.91% 和 0.97%。未将这一分配纳入正式 1K 输出候选；已有回放只有 72 个 decode 步，不能据此预测更长输出的总字节数和吞吐。[冻结分配](evidence/v2-dec11-qualification/prefill-slot-budget/tune-plan.json) · [保留集逐项复算](evidence/v2-dec11-qualification/prefill-slot-budget/heldout.json)。

原 4K 分块的长输入 C16 对照中，全部 5,120 个 15 行图重放步均有 1 个等待请求；余下 1,023 个 5 行步均无排队。已将客户端投递不足排除出前一组的原因。现有日志未记录拒绝第 16 个请求的具体调度分支。功耗采样未覆盖 C8、C16 的完整首尾边界，两格均缺有效能效值。[队列审计及日志](evidence/v2-dec11-qualification/graph-primary-pair.tESz0V/c16-queue.json) · [能效窗口审计](evidence/v2-dec11-qualification/graph-primary-pair.tESz0V/energy-audit.json)。

**图分页跨 prefill 复用候选**已在固定 gather 源码 `8785ff9f` 的独立分支构建，提交 `9edb8ab5`，镜像 `3b55ad41910c`，开关 `STRATA_W8_REUSE_PREFILL` 默认关闭。对超槽 prefill，在覆盖槽位之前读取设备侧实际归属，按前向与反向两种分波顺序分别计算需要搬运的六字段专家行。GMM 保留每个专家的原输入区间，在最终合并前还原全局路由顺序。失败路径沿用先清空归属、最后发布的顺序。额外的页表回读会等待设备完成，耗时须计入端到端比较。

对冻结路由模拟把一个已观测的 prefill 切成相邻两段，维持原 6,400 槽，C8 保留集 prefill 从 15,900 降至 11,053 行，C16 从 16,507 降至 11,544 行。后续 72 步 decode 分别从 6,272→6,226、9,107→9,062 行。这是模拟的分块调度；实测吞吐仍缺。600 组主机布局回放验证正反分波、原始行区间和六字段写入计划。上板探针使用真实第 20 层两段各 512 token 的冻结激活，覆盖直接接续、插入 decode 图重放、半途复制失败、六字段核验及 native 输出对照。通过正确性并测得层级收益后，独立进程继续同模式整模 G1。[分支及补丁](evidence/v2-dec11-qualification/p-reuse-prefill.kinN9F/reuse-prefill.patch) · [回放原始计数](evidence/v2-dec11-qualification/p-reuse-prefill.kinN9F/replay.json)。

G4 全驻留正式扫描的 C4 格完成 30/30，P95 TTFT 10.146 秒、TPOT 106.638 毫秒、E2E 119.178 秒，三项均在冻结上限以内，实际达到 C4，未观测到请求回收。[扫描格原件](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c4.json)。

**C8 调度日志时间分解（1024→128、40 请求）**。从三个原容器提取 Docker 接收时间戳，按消息内容逐条匹配性能格的原始日志，得到每臂 5 段连续 decode。B0、mapped、gather 三臂各有 634 个段内相邻 decode 间隔，中位数分别为 18.91、34.78、34.77 ms。634 段间隔合计为 11.94、23.74、23.78 秒。相邻 decode 段之间的 4 个间隔包含新一批 prefill、调度和边界 decode，三臂合计分别为 2.53、147.20、32.78 秒。Gather 对 B0 的 45.54 秒客户端总差中，11.84 秒位于连续 decode 段内，30.25 秒位于批间间隔，其余 3.45 秒在首个和末个 decode 报告以外。独立进程的排队与共享主机噪声仍包含在这些区间；这些数值不代表 GMM 或搬运算子耗时。跨 prefill 槽复用候选已接入 G1 后的 C8 同镜像 AB/BA，采用相同日志口径。[逐段时间及原始日志](evidence/v2-dec11-qualification/scheduler-phases.Hudr4d/)。

**校准 H1 的 NPU 热专家子图**已构建为实验镜像 `5989fb9e9867`（源码 `fb2d3e21`）。原 eager 紧凑行、固定形状 eager、固定形状 graph 三臂共用 CPU INT8 冷计算及原生加权合并。固定形状会额外投影占位行，最终按原 mask 覆盖；该成本与图重放的收益需要配对验证。分桶上限为每层 1/4/8/16 行各一个图。六个 C8/C16 真实调参样本在重复间轮换输入及路由，每臂 10 次预热、100 次成对计时，要求三臂逐位相同；图构建耗时和重放次数另外记录。设备结果待串行执行。[可复现构建和源码](evidence/v2-dec11-qualification/h-hot-projection.cPlIqG/)。

**旧 mapped eager 的算子证据**。恢复单个 1K 输入的 Ascend profiler 原始 trace，按 `step[EXTEND]`/`step[DECODE]` 对应的主机时间戳裁剪各条轨迹。22.788 秒的 prefill 标记内，43,347 次 `aclrtMemcpy` 的主机调用区间并集为 7.121 秒，43,724 次 `aten::copy_` 的区间并集为 6.506 秒，二者可能重叠。8 次 decode 标记内，硬件 `_rows` gather 为 177.57 ms，`fast_decide` 为 4.13 ms；二者均排除 Python 同名事件。这验证了旧 prefill 的逐行提交成本，并为 decode 的设备读取提供了采集口径。该次 profiler 原始响应未留存，各硬件任务也可能跨越主机标记边界，不能将这些时长直接归入 C8 无探针结果。[原始 trace、启动参数及分项区间](evidence/v2-dec11-qualification/profile-wave-mapped-eager.H5xWoo/)。

G6 增加同卡的 vLLM-Ascend 0.23.0.post1 补充对照。历史服务的 W4 镜像和参数仅用于确认后端可用线索；本次加载与 SGLang 相同的 W8 index `375cade0`，48 GiB 无 swap，C4/C8/C16 各 1024→128。单独记录 eager、graph-only、graph+MTP2，后两者分别检查实际 target 行数 C 和 3C、图分派与草稿计数。已确认镜像身份、W8 路径及脚本，等待单卡窗口。0.30 单独保留原始启动失败和 SoC 初始化诊断，两个版本各自报告。[启动入口](dec11/qualify_v023_w8.sh)。

**自由生成输出与实际图覆盖复核。** 1024→128、C8、40 个独立到达的请求，三臂输入和服务客户端摘要相同。完整 128-token 序列对 B0，mapped 有 18/40 条相同，gather 有 13/40 条相同；两种分页之间有 9/40 条相同。终止长度、成功数和吞吐可复算，完整序列的一致性存在差异。对独立 G2 固定 8 请求 ×64 步原件复算，三对 AB/BA 的 512 个位置全部有相同的两个最高分 token、对应分数及提交 token，其中 10 处最高分并列。固定同前缀 G1、固定调度 G2 与独立请求自由生成各自保留范围。已安排相同 40 条输入、每条 128 输出、五组固定 C8 的双臂补测，逐步记录实际请求顺序、槽位及首次分歧前缀的原始前两名。当前证据不能把自由生成分歧单独归为分页算术或调度。[逐请求流和三臂摘要](evidence/v2-dec11-qualification/gather-graph.SVViTe/stream-audit.json) · [固定批次前两名复算](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/ordered-top2.json)。

正式 G3 和长输入快筛的审计改用原始请求事件重算已提交吞吐、三项 P95、稳态 decode，并由 `server-window.log` 独立重算实际行数与图重放比例。正式格另外比较每轮完整输出序列、真实启动池及冻结镜像。此前只有 15/5 行的 C16 已作为负例，确认会被这项检查排除。[审计实现](dec11/audit_service_stream.py)。

G4 全驻留 8K→1K 的 C1 格完成 30/30，实际记录 30,720 个单行 decode 步，未记录请求回收。P95 TTFT 0.735 秒、TPOT 91.40 毫秒、E2E 94.22 秒，三项均通过预先冻结的上限。[扫描原件](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c1.json)。

**Flash 的图内槽位约束与 35B 的容量试验。** 以冻结的 43 层、每层 256 专家、Top‑6 的 Flash 元数据，假设使用同类六字段 W8，当前设备分页单波条件 `路由条数 ≤ 槽数` 要求 C8/C16 每层至少 48/96 槽。专家 HBM 下界为 48.47/96.94 GiB。扣除本卡记录的空闲占用后，C8 只余 12.20 GiB 给共享层、KV 和其他运行时分配；C16 单是专家已超过可用量 36.27 GiB。全量映射主机 bank 还需 258.50 GiB。此处没有部署 Flash，也没有验证其权重布局、TP 扩展或 MTP。[按并发及验证形状拆分的推算](evidence/v2-dec11-qualification/flash-graph-envelope.json)。

35B 独立源码 `abcf2895`、镜像 `cd71f9337d2f` 增加默认关闭的图内分波。每个 token 的全部 Top‑8 同波执行，分波依次调用原生加权合并，然后按 token 行拼回；C16 在 64/96 槽均分两波。固定 40 层全部同槽数，保留集 72 步 C16 的六字段逻辑换入均值为 128 槽 867.1、96 槽 1,617.6、64 槽 3,044.7 MiB/步，物理专家槽分别为 15.09、11.32、7.54 GiB。该回放包含更换页表状态对后续步的影响。减少槽位能降低权重占用，同时增加搬运；上板比较原生全驻留图和三个槽位档，逐位输出及回读六字段均作为前提。[固定源码、构建和逐步计数](evidence/v2-dec11-qualification/p-decode-waves.n0WEQm/)。

另为原 6,400 槽 Graph gather 增加同镜像 G5 专项，沿用 C8/C16 混合、连续 ≥60 分钟且 ≥1,000 请求。每层的直接 ACL 注册与 PyTorch pinned allocator 分开观测，对账 36 层 ×6 个 bank 的注册地址、大小和寿命，并从实际运行日志复核每次 decode 的图分派；设备排队中。[稳定性审计](dec11/audit_graph_soak.py)。

G4 全驻留 C2 格完成 30/30 个 8K→1K 请求，实际 15,360 个双行 decode 步。P95 TTFT 1.300 秒、TPOT 91.29 毫秒、E2E 94.45 秒，三项均通过冻结上限，未观测到请求回收。[C2 原始格](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c2.json)。

对已完成 C8 的调度报告时间窗复核主机争用，gather 有 5 个完全位于窗口内的 CPU 采样区间（覆盖 83.85%），系统进程 PID 1869 平均消耗 29.45 个逻辑核；mapped 的 17 个区间（90.66%）对应 29.32 个。B0 的调度窗口只有 14.75 秒，采样两端均跨界，没有完全落在其中的 10 秒区间，因此无法用这些样本估算同口径 B0 的争用。现有吞吐及 P95 保留实测原值。[区间原始计数与覆盖率](evidence/v2-dec11-qualification/scheduler-phases.Hudr4d/host-windows.json)。

**构建交付验证。** 从固定 SGLang 上游提交的独立浅仓库恢复全部实验分支，检查 7 个 Git bundle、11 个镜像的父子关系及 76 个构建上下文文件。原机禁网、未挂载 NPU、使用 Docker 构建缓存重放全部 11 种构建，输出镜像 ID 均与实测记录一致。在 Windows 对归档及内置文件清单再次校验。该结果证明本机缓存构建可复现，异机无缓存编译和新硬件运行资格另计。[交付包与重建说明](evidence/v2-dec11-qualification/w8-delivery.WYelYn/README.md) · [构建记录](evidence/v2-dec11-qualification/w8-delivery.WYelYn/build-replay.json)。

G4 全驻留 C6 格完成 30/30 个 8K→1K 请求，实际 5,120 个六行 decode 步，无请求回收；P95 TTFT 3.662 秒、TPOT 95.30 毫秒、E2E 99.25 秒，均通过冻结上限。这个同一全驻留 eager 服务在 C1/C2/C4/C6 的前 30 条输入完全相同。复算 1,024-token 完整输出摘要，C2、C4、C6 间各 30/30 条相同，而 C1 与三档的比较各 0/30 条相同。该结果说明同一镜像未分页时，改变并发也能伴随输出分歧。它没有保留首个差异 token 的分数，也不说明此前 C8 跨镜像的分歧由哪个算子引起。[C6 容量格](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c6.json) · [已归档 C1/C2/C4 原始流的复算](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-cross-concurrency.json)。

**Decode 权重矩阵与元数据耗时。** 对已归档 mapped eager 的 C1 硬件流，按 360 次实际 router kernel 顺序区分一次 prefill 与八次 decode，再核对原生 4 层和分页 36 层的顺序。八步共有完整的 288 次分页专家调用，逐次验证 `fast_decide`、六次 gather、两次 GMM、SwiGLU 及最终加权合并。单硬件流从决策到合并的累计跨度 309.49 ms，其中 gather 185.59 ms（59.97%）；W13 和 W2 权重矩阵占 gather 的 96.72%，其余四个字段合计 6.09 ms。分母不含 attention、原生驻留层或主机调度。主机 PCIe 端点与上游桥观测到协商 32 GT/s ×16；这只确认链路协商情况，无法直接推算 mapped gather 的有效载荷速率。相同 910B 冻结图镜像中的后端比较将保持六字段和真实路由不变，仅改变权重矩阵 tile 和程序数，六条训练路由选定后再评估六条独立保留路由，硬件结果待测。[288 条逐层计时](evidence/v2-dec11-qualification/profile-wave-mapped-eager.H5xWoo/decode-hardware-fields.json) · [PCIe 只读快照](evidence/v2-dec11-qualification/profile-wave-mapped-eager.H5xWoo/pcie-link-snapshot.json)。

**单卡执行顺序。** G4 全驻留与同步分页分别保持一个服务进程完成九格。全驻留进程结束且九格资格校验通过后、启动候选之前，启用一次串行设备锁交接，供已排队的性能和正确性实验执行。独立临时锁已实测等待者取得锁及原持有者重新取得锁。G4 冻结负载、延迟阈值和服务软硬件配置不变。[交接前检查](dec11/yield_g4_boundary.py)。

G4 全驻留 C8 实测完成 40/40 个 8K→1K 请求，观察到 5,120 个八行 decode 步，无请求回收。P95 TTFT 4.85 秒、TPOT 96.25 毫秒、E2E 100.54 秒，三项均通过预先冻结的上限。原始请求流与设备日志已归档，已从客户端事件复核产出数量和延迟。在分页候选同档运行前，这一结果仅属于全驻留基线。[C8 原件](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c8.json) · [归档审计](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-c8-audit.json)。

**匹配自由生成序列后的延迟复核。** 在 1024→128 的 C8 三臂快筛中，筛出相同输入且全部 128 个输出 token 与 B0 相同的请求。gather 13 对、mapped 18 对，每一对的 TTFT、首 token 到末 token、E2E 均比 B0 长。gather 的配对时间差中位数分别为 6.26、2.54、8.80 秒。去掉首批 8 个请求，gather 仍有 11 对，分别为 6.26、2.54、8.80 秒。这说明观察到的回退也发生在输出完全相同的请求上。该事后子集的调度和主机负载未配平，不替代整格指标。[逐对原始时长](evidence/v2-dec11-qualification/scheduler-phases.Hudr4d/matched-output-latency.json)。

校准 H1 的 H0/H1/H2 层级消融已接入独立的 profiler 采样，测量 CPU 实际 `w8_grouped` 调用区间并集与 NPU 两次热专家 GMM 的交集，并用串行 H0 验证零重叠。另加入 H3 同源量化、同槽布局的 per-token 合并，对比原生有序 H1 的 FP32 回传字节、误差及裸测时间。两项均等待设备。vLLM-Ascend 0.30 另构建了默认关闭的 inspector 初始化镜像 `e46f5aa95c06`，仅让独立模型检查子进程初始化真实 NPU。与未修改 stock 的配对验证使用注册的 `AscendQwen3_5MoeForConditionalGeneration` 类；只在实际 inspector 通过后触发同模式和最佳配置服务筛选。[修复范围及镜像](evidence/v2-dec11-qualification/g6-inspect-build.06Le0g/inspect.patch)。

**调度成本模型的独立验证。** 用相同路由和槽位的校准 K/P 层级数据，C8/C16 各用 15 条 tune 路由拟合、再各用 15 条独立保留路由评分。Graph 分页 P50 随每增加一个唯一冷专家分别增加 351.2/349.9 微秒，保留集上的绝对百分比误差中位数为 0.33%/0.60%，最大值为 1.65%/1.63%。把单专家六字段 3,164,160 字节除以该斜率，等效为约 9.0 GB/s，反映该层端到端成本的边际变化。CPU 模型额外计入冷路由条数，保留集误差中位数 4.03%/3.27%。只适用于已测的固定 128 槽、四核、暖权重窗口。已测集没有 CPU 获胜的样本，不据拟合曲线外推切换阈值。[模型、系数与逐项预测误差](evidence/v2-dec11-qualification/calibrated-cost-pair.4Wif2U/heldout-cost-fit.json)。

G4 的全驻留 C12 格 60/60 个 8K→1K 请求成功，实际 5,120 个十二行 decode 步，无请求回收。P95 TTFT 7.22 秒在 11.24 秒上限内，TPOT 173.79 毫秒超过 115.58 毫秒，E2E 180.46 秒超过 129.40 秒。C12 因后两项延迟超限而未通过；已测通过的最高档是 C8。后续仍测试 C16/C24/C32，不能据此认定最终最高并发。已用 60 条原始流独立复核输出数、设备行数和三项 P95。[原格](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c12.json) · [原始流与服务日志](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-c12.tar.gz)。

**全驻留 C8→C12 的延迟上升发生在 decode。** 同一进程前 40 条输入及其全部 1,024 个输出 token 逐条一致，40 对中每一对 C12 的首至末 token 流式时间都更长，差值中位数 74.90 秒；TTFT 配对差值中位数 1.43 秒。两个并发档均有五段连续 1,024 步的满批 decode，每个 decode 日志的队列均为 0。每段首末调度报告相隔 C8 93–96 秒、C12 156–173 秒。全格已提交吞吐 82.85→70.73 tok/s。两档样本窗口均未发生 swap，整卡 HBM 峰值 52,623/52,625 MiB，外部进程平均 29.59/29.37 个逻辑核。由此定位到连续 decode 变慢，尚无证据把差异归因于具体 NPU 算子。[配对时延与调度记录](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/c8-c12-decode.json) · [资源窗口](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/c8-c12-resources.json)。

G2 六进程资源核对：三对的物理专家表均减少 11.316 GiB，其余非 KV/GDN 显存增加 2.904–2.907 GiB，净节省 8.409–8.412 GiB。其余项是从实测峰值扣除专家表和实际 KV/GDN 所得的残差，尚无法逐项归因。表中已补充同一批 G2 请求窗口内的进程 RSS；快筛 RSS 和全生命周期峰值另列。[逐轮 HBM、RSS、PSS 对账](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/host-device-tradeoff.json)。

G4 全驻留 C16 真实完成 80/80 个 8K→1K 请求，5,120 个十六行 decode 步，无请求回收。P95 TTFT 9.58 秒在冻结上限内，TPOT 170.85 毫秒及 E2E 178.01 秒超限。全格已提交 97.73 tok/s。该运行使用 32 个请求槽及 eager；此前 Graph 配置只有 16 个槽，两个 C16 结果不能视为同模式配对。[完整 C16 格](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-base-c16.json)。

对 3 对完全相同的调度序列进一步对账：每对均有 66 组对应前向。候选的 PyTorch 已分配 HBM 比 B0 少 11.355 GiB，已预留 HBM 少 8.389 GiB；在全部 198 个配对采样点，候选“已预留减已分配”的余额均比 B0 多 2.966 GiB。整卡净节省与预留量差异只相差 21–24 MiB。六次启动日志显示，图捕获阶段另增 B0 0.56 GB、候选 0.53–0.54 GB（日志原单位）。计数器支持把此前约 2.9 GiB 差额优先定位到分配器保留空间；无法从这些数据认定该空间可回收、由碎片导致或服务中可释放。[逐前向对账](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/allocator-accounting.json) · [六次启动记录](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/startup-memory.json)。

G4 全驻留 C24 的 120 个请求全部返回 1,024 个 token，实际 5,120 个二十四行 decode 步。P95 TTFT 13.88 秒、TPOT 173.54 毫秒、E2E 179.62 秒，三项均超出冻结上限；吞吐 137.46 tok/s。重新从 C1 至 C24 的八格原始流核对提交数、事件时钟、三项 P95、服务端 decode 行数和请求回收，已通过的最高档仍为 C8。分页候选的容量收益待配对。[八格复算](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-stream-audit.json) · [C24 原始归档](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-c24.tar.gz)。

**动态调度的可达收益。** 对历史同步分页 P 和四核 H1，逐格从原始 100 次计时复算，在 C8、C16 各 15 条保留路由的两种前序状态里，H1 分别赢了 30/30。旧表在每档有 28/30 个状态未命中并默认回到 P。以调参集选择默认臂会选 H1，复算所得速度与最佳固定策略相同；即使每次零开销、预知两个候选的耗时，收益上界也仅为 1.00×，低于 1.05× 筛选门槛。这一结果针对上述两个后端和计时边界。校准 CPU 与映射分页的对照另用独立数据，不能沿用旧表默认值。[逐格上界、回退路径和原始文件散列](evidence/v2-dec11-qualification/scheduler-headroom.json)。

全驻留 eager 的 G4 扫描已完成。最后一档 C32 完成 160/160 个请求，实测为 5,120 个 31 行 decode 步（均有 1 个请求排队）及 1,024 个 5 行步；未出现 32 行。P95 TTFT 18.44 秒、TPOT 177.55 毫秒、E2E 184.57 秒，三项均超限。在冻结的 8K→1K、491,776 KV token、32 个 GDN 槽配置下，九档中最高通过并发为 C8。候选容量扫描在单卡队列中。[九档原始流复算](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/scan-stream-audit.json) · [实际池与卡释放记录](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/base-scan-audit.json)。

**校准 CPU/NPU 并行。** 对第 0 层 C8/C16 各三条真实调参路由，每臂交错预热 10 次、计时 100 次。相同原生合并的 H1 相对串行 H0 得到 1.072×/1.081×。逐路由紧凑回传 H2 相对 H1 为 0.965×/0.972×。CPU 加权聚合 H3 将预测输出载荷从 512/1,024 KiB 降为 64/128 KiB，相对同次 H1 为 1.009×/0.992×；六条路由都通过层级容差，但输出未逐位相等，最大绝对差 0.000244。按每档第一条路由独立抓取一次 trace，H1 的 CPU 任务分别覆盖 68.75/62.25 微秒的热 GMM，而实际 VNNI 投影与热 GMM 的交集均为零；H2 在 C8 为 30.25/71.00 微秒、C16 为零。此次 trace 未导出可识别的 DMA 任务，方向耗时缺测。历史 trace 的 DMA 时间单独保留。[新候选的裸测及时间线复算](evidence/v2-dec11-qualification/h-compact-layers.6hs7A8/verified.json) · [原始 6 份 trace 与 1,200 组配对轮次](evidence/v2-dec11-qualification/h-compact-layers.6hs7A8/raw.tar.gz) · [历史 DMA 方向复核](evidence/v2-dec11-qualification/historical-h-transfer.json)。

**校准 H1 的投影启动时序。** C8 的首个 VNNI 调用比末个热 GMM 结束晚 103.00 微秒，C16 晚 557.25 微秒。按相同两次采样，两个热 GMM 的活动时长分别只有 CPU 冷专家任务跨度的 0.73%、0.79%。这些区间支持将启动前准备和 CPU 总计算成本分开排查，仅改变两个热 GMM 的提交次序很难覆盖毫秒级冷任务。每个并发档仅一次带探针调用；裸测耗时见前表。[原始区间复算](evidence/v2-dec11-qualification/h-compact-layers.6hs7A8/h1-alignment.json) · [四线程与 NPU 时间线](evidence/v2-dec11-qualification/h-compact-layers.6hs7A8/h1-timeline.png)。

同一 gather 后端的 AB/BA 首臂 eager 已完成。实际 640 个 C8 decode 步，40/40 个 1K→128 请求，30.55 已提交 tok/s，P95 TTFT 57.38 秒、TPOT 375.89 毫秒、E2E 70.77 秒。调度日志显示 15 次 prefill（1、3、4 请求各五次），635 个相邻 decode 报告间隔的中位数为 104.51 毫秒。真实计数按四次启动独立保留，待闭合后计算配对增益。[首臂原始归档](evidence/v2-dec11-qualification/gather-mode-pair.iFJgrK/eager-0-cell.tar.gz) · [首臂复算](evidence/v2-dec11-qualification/gather-mode-pair.iFJgrK/eager-0-audit.json)。

**同后端 Graph/eager 四进程复核。** 1K→128、C8，每臂 40 请求。eager/Graph/Graph/eager 吞吐依次为 30.55、84.49、83.78、29.79 tok/s，配对中位提升 2.789×。每对完整输出序列相同分别为 0/40、2/40；两次 Graph 自身一致 13/40。实际 prefill 批次有差异。Graph 挂载了已有 Triton 缓存，两个 eager 私有缓存均在计时窗口内写入 10 个新的 NPU 二进制；不能把全部提速归于图重放。排除第一批和所有 prefill 间隔后，后四批连续 decode 的报告间隔中位数依次为 104.74、34.36、35.51、105.72 毫秒。实际同缓存复测使用同一快照的四份独立拷贝、相同完整负载预热，并另行比较固定顺序生成的 40 组 token。已排队。[四次原始请求与调度对账](evidence/v2-dec11-qualification/gather-mode-pair.iFJgrK/verified.json) · [后四批 decode](evidence/v2-dec11-qualification/gather-mode-pair.iFJgrK/decode-tail.json) · [同缓存复测入口](dec11/qualify_gather_cache_controlled.sh)。

全命中第 20 层，128 槽，C8 图内全驻留与分页 P50 分别为 198.88/206.44 微秒，C16 为 189.58/236.29 微秒。每模式对照交错预热 10 次、测量 100 次，并回读实际换入数为零。C16 在没有权重换入时仍多 46.71 微秒。本试验能定位分页执行路径的额外开销，不能单独区分其路由决策、映射和空 gather 的份额。[四档统计](evidence/v2-dec11-qualification/all-hit-ab.MJeoO5/summary.json) · [原始计时](evidence/v2-dec11-qualification/all-hit-ab.MJeoO5/cells.jsonl)。

**同路由同载荷的三种传输后端。** 第 0 层 C8，共 19 个专家、60,119,040 个有效字节，每臂 100 次。自提交到消费者可用的 P50 为同步 ACL 159.96 毫秒、注册内存异步 ACL 57.58 毫秒、映射 gather 6.88 毫秒。异步 ACL 设备时间 5.05 毫秒，gather 为 6.65 毫秒；前者设备活动更短，但主机观测到的可用时间更长，114 次与 6 次提交的完整路径值得区分。同步 ACL 的 114 次主机调用有记录，设备端同步 DMA 时长仍缺测。四次恢复检查在第 20 层通过：128 个专家的六字段只搬前三个后注入异常，下一次图重放重新装满 128 槽，输出与原生相同，每次回读的 405,012,480 字节均与槽位归属一致。[传输实测](evidence/v2-dec11-qualification/transport-three.gZYBZI/audit.json) · [恢复验证](evidence/v2-dec11-qualification/graph-recovery.U6Y6uL/result.json)。

16K prefill chunk 的首个 B0 进程在加载权重后，因自动静态显存比例 0.5511603125 小于最低 0.5999，未成功建立 KV 池，未产生性能请求。恢复试验已把 quick、G2 和 formal 启动参数统一固定为旧 B0 真实生效的 0.7731040624999999，保持相同的 517,504 KV token 请求值、16 个请求槽和 48 GiB 容器上限，两臂仍需验证实际池与图覆盖。[原始报错和旧 B0 配置](evidence/v2-dec11-qualification/graph-primary-chunk16k.WXlx1d/startup-audit.json)。

MTP2 eager 原有第 9 个 token 的分歧已定位到目标模型验证的第 3 行。依据序列长度逐步递推、15 次 verify、30 个提案、17 个接受 draft 及最终 32 个 ID，将该请求与另外 8 次窗口内/邻近验证区分。前 8 个 token 与无 MTP 的 B0 一致；第 9 个 token 在目标验证行的 Top2 为 ID 22（19.75）、17（19.375），实际提交 22，无 MTP 的 B0 提交 17。该行对应两枚提案均已被接受后的目标额外 token。现有结果支持检查目标验证形状与共享前缀状态对 logits 的影响，无法据此判定发生 KV/GDN 回滚错误。已修复诊断按原始事件条数统计引起的误判，额外 6/7/8/9 前缀试验重新排队。[已提交链与状态记录](evidence/v2-dec11-qualification/mtp2-prefix-diagnostic.MkVun7/recovered-prefix-0.json)。

**复用上一波的物理专家槽已获得单层正收益。** 第 20 层真实 prefill 的后 512 行有 189 个唯一专家，128 槽。重复同一输入和前置槽状态，原方案每次搬 598,026,240 字节；开启复用后，连续 prefill 搬 275,281,920 字节，含一次间隔 decode 时搬 278,446,080 字节。每臂每场景 100 次，完整层 P50 分别从 68.01 降至 32.67 毫秒（2.082×）、从 68.03 降至 33.07 毫秒（2.057×）。输出逐位等于同层全驻留；另对 11 条专家行前三字段注入中断，下一次图重放重新装载，随后 prefill 恢复。已晋级独立整模 G1，尚未取得该候选的服务吞吐或 G2。[原始时间和实际提交计数](evidence/v2-dec11-qualification/reuse-prefill-layers.jLEJNj/result.jsonl) · [恢复结果](evidence/v2-dec11-qualification/reuse-prefill-layers.jLEJNj/recovery.json)。

4K chunk 的 C16 诊断已在原生 B0 调度器中记录五次相同转移：已有 14 个请求运行时，当前 prefill 列表已占 1 个名额，恰好等于当时的可分配数，调度器将 `batch_is_full` 置真。下一步变为 15 个运行、1 个等待，仍有 1 个空闲且可分配的请求槽，但 `already_full` 提前返回。该格实际 5,120 个 15 行步和 1,024 个 5 行步，全部重放；没有 16 行步。证据定位了标志跨步保留后跳过接纳的分支。16K chunk 的独立修正配置仍需实测。[逐步分支样本](evidence/v2-dec11-qualification/admission-c16.8afvO4/admission.jsonl) · [运行格](evidence/v2-dec11-qualification/admission-c16.8afvO4/summary.json)。

**同卡 vLLM-Ascend 0.23.0.post1 的 eager 对照已完成。** 1,024 输入、128 输出，C4/C8/C16 分别完成 30/40/80 个请求。vLLM 已提交 25.25/66.07/117.39 tok/s，冻结 SGLang 全驻留 B0 eager 为 34.78/104.79/177.20 tok/s。双方使用相同只读 ModelSlim W8、输入和并发、同一张卡及 48 GiB 容器配额，来自不同运行窗口；两个引擎的物理 KV 预算没有证明相同。跨引擎 128-token 完整序列三档均无逐条一致样本；数据仅作服务速度对照。0.30 以及最佳配置仍分别验证。[原始流、峰值并发与 P95 复核](evidence/v2-dec11-qualification/g6-v023-eager.QLuhKx/paired-eager.json)。

**校准 H1 支持热专家分段捕图，在 C16 未获得收益。** 每档三条变化的真机路由，冷专家四核线程池和最终原生合并在图外。C8/C16 各重放 330 次，验证压缩 eager、固定形状 eager 与分段图逐位相同。相对压缩 eager，整层速度为 1.043×/0.983×，相对固定形状 eager 为 1.072×/0.992×。独立 trace 记录 C8 的路由与激活 D2H 256/32,768 字节、冷结果 H2D 524,288 字节；C16 三项依次为 512、65,536、1,048,576 字节。该时长是调用端等待在内的区间。C16 的一次诊断调用中，输入量化用时约 1.63 毫秒，首个 VNNI 投影在冷任务开始后约 3.54 毫秒进入。暂保留分段图为实验选项。[裸测与真实调用时间线](evidence/v2-dec11-qualification/h-hot-layers.2mlsKa/verified.json)。

复用候选在完整 G1 通过后直接进入独立 B0/复用四主格筛选，与原 gather 及同镜像开关对照分别记录。使用同一冻结复用镜像重测三对等 KV/GDN 的 G2，独立记录显存与容量价值。主格快筛有吞吐增长且 G2 达标后，启动同一镜像的 30 格正式 AB/BA。原候选的 G2 不计入复用候选。[候选独立验证入口](dec11/qualify_reuse_primary.sh)。

vLLM-Ascend 0.23.0.post1 Graph-only 快筛三档全部完成。C4/C8/C16 分别为 64.24/217.01/269.83 tok/s，相对本引擎同镜像 eager 为 2.54×/3.28×/2.30×。从完整图统计刷新窗口中核实实际目标行数为 4/8/16 的 FULL 分派次数分别为 723/339/524；这些计数仅覆盖完整日志窗口。与同引擎 eager 比较，完整输出一致为 17/30、30/40、3/80。MTP2 单独检验 3C 目标行数及接受计数。[逐档原始流和图统计独立核验](evidence/v2-dec11-qualification/g6-v023-series.qWvG7U/two-modes.json)。

按同一输入前半段留下的真实槽位归属，在冻结保留的 C8/C16 路由上，允许后半段任意重排处理顺序与槽位，至少仍需装入所有“后半段使用且原先不驻留”的专家。两半合计当前复用方案分别换入 11,053/11,544 行，理论下界为 10,968/11,467 行，差 85/77 行，即最多再降 0.77%/0.67%。该推算沿用将一次 extend 切为相邻两半的模拟，只约束本组输入的权重读取；不涵盖新调度布局、实际服务时延或后续 decode。[逐层下界对账](evidence/v2-dec11-qualification/p-reuse-prefill.kinN9F/slot-headroom.json)。

同模式跨引擎 C8 单独复核：vLLM-Ascend 0.23.0.post1 全驻留 Graph-only 217.01 tok/s，SGLang 全驻留 Graph 180.24 tok/s，前者为后者 1.204×。相同 W8、相同 40 个请求和提交口径；vLLM 启动日志报告 KV 容量 777,069 token，SGLang 为 517,504，两个进程运行窗口也不同。C8 的 40 个完整生成序列跨引擎无逐条相同样本。此结果用作实际服务参考，不作等 KV 的候选验收。[容器身份、执行形状与日志值](evidence/v2-dec11-qualification/g6-v023-series.qWvG7U/same-mode-c8-graph.json)。复用候选若通过正式 G3，将沿用该候选自己的镜像、16K chunk 和固定内存比例进行 G5 连续稳定性与直接注册内存审计。[同一候选的 G5 入口](dec11/qualify_reuse_soak.sh)。

**vLLM-Ascend 0.23.0.post1 的 MTP2+Graph 快筛已实跑完成。** C4/C8/C16 的已提交输出为 113.95/277.75/365.85 tok/s，同版本相对 Graph-only 为 1.77×/1.28×/1.36×。在完整图统计刷新窗口，目标 token 行数 12/24/48 的 FULL 分派分别有 159/173/182 次，真实 draft 接受比例为 68.6%/63.7%/66.1%。与同版本 Graph-only 比较，整条 128-token 回复逐条相同为 0/30、0/40、1/80。该结果证明 MTP 真实执行且提高这三格的服务吞吐；尚不能据此认定两种模式精度等价。SGLang 的 MTP 专项和 vLLM 0.30 分开保留。[全部三种模式独立审计](evidence/v2-dec11-qualification/g6-v023-series.qWvG7U/three-modes.json)。

**固定顺序的自由生成。** 将相同的 40 个 1,024-token prompt 分为五批，每批顺序提交 8 个请求，各生成 128 token。B0 和冻结 gather 各实际执行 10 个四请求 prefill、640 个八请求 decode。650 次前向的请求 ID、顺序、序列长度、请求槽和图分派一致；40/40 个完整输出相同，5,120 个有相同前缀的位置所记录的 Top2 ID 与分数也全部相同。两臂分别有 99 个 Top2 同分位置。原来的自由到达测试中仅 13/40 个完整序列一致，固定顺序与自由到达同引擎比较分别为 B0 14/40、gather 8/40。该比较表明原分歧没有在这次固定调度中重现。实际 KV 池 B0 为 517,376 token、gather 为 517,504，相差一页（2.5 MiB），两边 GDN 均为 16 槽；严格等池审计如实判为未通过，仅给出生成及调度的独立核对，不用于 G2/G3。[原始双臂 trace](evidence/v2-dec11-qualification/ordered40.8kfYJG/ordered-evidence.tgz) · [对齐结果和池配置](evidence/v2-dec11-qualification/ordered40.8kfYJG/descriptive.json)。

复用候选另增加隔离的服务流量归因。完整 G1 通过后，两次独立服务使用同一冻结 W8 镜像和开关前后两个模式，接受相同的有序 C8 请求。在每个实际 decode 重放结束后读取 36 个分页层的设备 `cnt`，并记录每次非捕获 prefill 实际提交的六字段行数。输出和完整调度都相同时才配对比较负载。诊断进程单独启动，其同步时间不计入服务吞吐。[采样路径](dec11/reuse_traffic_observer.py) · [配对验证](dec11/audit_reuse_traffic.py)。

**CPU 激活量化优化。** 在已校准 H1 的隔离子镜像 `6ee18bc3ac64` 中增加可选 AVX2 输入量化内核；保留原 ModelSlim W8 权重与整数投影。逐位核对 31,616 种峰值的 505,856 个带符号测试值与标量浮点参照；另用真实 910B 路由算子已归档的 294,912 个原生 INT8 输出码独立核对，差异为零。非有限值、极小峰值以及不兼容形状走原量化路径。实际 C8/C16 各自的调参、保留路由已接入计时；整层比较还须逐次检查量化码、scale 和最终输出。[源码和冻结镜像](evidence/v2-dec11-qualification/h-router-avx2.mxJH6o/) · [原生算子输出对照](evidence/v2-dec11-qualification/router-quant-avx2/native-table-parity.json) · [实机层级比较](dec11/router_avx2_layers.py)。

### 2026-12-12：图内分页 G5、同步分页 G4 中间结果、vLLM 0.30 对照

冻结的 6,400 槽图内 gather（4K chunk，未启用 prefill reuse）完成 3,624/3,624 个请求，实测 3,607.34 秒，C8、C16 各 4,832 个 decode 步全部 replay。排除 24 个预热请求；输入 1,024、输出 32。直接注册的权重缓冲稳定为 29,160,898,560 字节；预热后 reserved 峰值未增长，pinned allocator 峰值增长 16 字节。cgroup 峰值 40.21 GiB，宿主可用内存最低 19.40 GiB；无 swap、未见设备错误，退出后 NPU 无进程。因此该候选通过 G5。带 prefill reuse 的新镜像须独立通过。[G5 原始记录](evidence/v2-dec11-qualification/g5-gather-graph.5ywT1R/) · [可复算结果](evidence/v2-dec11-qualification/graph-g5-series.DkKVIk/result.json)。

在 8K→1K 的 **同步分页 eager** 容量扫描中，从原始 SSE 和服务端日志独立重算六格，C1/2/4/6/8/12 分别为 5.36/5.63/7.08/7.61/7.94/8.32 已提交 tok/s。六格均超过冻结的 TTFT、TPOT、E2E 三项 P95 上限。C4 完成 30/30，实际 7,168 个四行步，P95 为 157.24 秒、509.78 毫秒、606.84 秒，对应上限为 11.24 秒、115.58 毫秒、129.40 秒。未据此推断其他并发、图内分页或整模显存收益。[六格复算与原始归档摘要](evidence/v2-dec11-qualification/dec11-g4-capacity.S2TAtg/candidate-first6.json)。

同宿主 vLLM-Ascend 0.30 的 stock 镜像，W8、TP1、48 GiB 限制，1024→128 三格的并发、请求总数、终端提交事件与匹配的输入指纹经独立审计。下表仅作 G6 快筛，不是候选相对 B0 的 G3 验收。

| vLLM 模式 | C4（30 请求） | C8（40 请求） | C16（80 请求） |
|---|---:|---:|---:|
| Eager，已提交 tok/s | 27.64 | 62.36 | 121.93 |
| Graph-only，已提交 tok/s | 144.93 | 315.02 | 489.82 |
| Graph + MTP2 | 启动失败 | 未测 | 未测 |

MTP2 配置包含 3 至 48、步长 3 的全部 target capture sizes。首个可定位失败是 **初始化 KV 元数据时，GDN builder 创建 `spec_sequence_indices_cpu` 的 pinned CPU tensor**，`aclrtMallocHostWithCfg` 返回 207001 / EL0004；容器退出码 1、未被 cgroup OOM kill。不能据此归因于图捕获耗尽 HBM。下一次复现应分别采集主机可用、cgroup peak/events 与锁页分配，保留完整捕图范围与 48 GiB 限额。[客户端复算](evidence/v2-dec11-qualification/g6-inspect-pair.fwHJey/service-audit.json) · [失败运行日志](evidence/v2-dec11-qualification/g6-v030-inspected-graph-mtp.zehVGM/server.log)。

在单层 held-out 的六个真实 fixture 上，将 gather tile 从 4096 改到 tune 选定的 2048（均为 32 programs），P50 加速仅 1.001–1.004×。第 20 层 C16 三个连续真实路由从空缓存开始，64/96/128 槽图重放序列 P50 分别 13.78/13.90/13.48 ms，全驻留为 0.55 ms。调整 tile 尚未解决冷权重成本，均为层级样本，不是已提交 tok/s。[逐样本时延](evidence/v2-dec11-qualification/gather-tiling.GI1uYB/heldout.jsonl) · [序列回放](evidence/v2-dec11-qualification/decode-wave-layers.1Zby5m/result.json)。