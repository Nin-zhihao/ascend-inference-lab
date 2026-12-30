# 910B 专家缓存实验设计与验收协议

## Context

动机见 proposal.md。本文件记录 2026-11-16 的只读调查、实验决策和本次新设验收目标；不是已实现或性能通过报告。需求足以进入 PoC 实施，未知的驱动兼容性、槽布局和实际收益通过阶段门禁解决，不能预先认定成功。

### 证据分层

|证据|范围与结论|本次用途|
|---|---|---|
|Windows dev-doc 中 qwen36-35b-w8a8-20261017/final/35BW8_REPORT.md|x86、用户 labuser，非当前 ARM 机；30 格/930 请求，MTP2+图模式|协议参考，不能当目标机性能基线|
|dev-doc 中 qwen36-35b-w4a8-20261019/双方案对比_REPORT.md|x86；权重 38.0211→23.3336 GiB，KV 13.90→28.58 GiB，设备采样峰值反而 58125→58533 MiB|证明必须区分权重、KV 与设备总量；W4 速度非必然更快|
|dev-doc 中 qwen36-35b-kv32-20261023/PROGRESS.md|严格十进制 32 GB 与 32 GiB 不同；部分终态未确认|不继承“已达到32GB”结论，也不把32GB设为本次硬指标|
|dev-doc 中 qwen38-concurrency-20261015/实验协议.md 与 concurrency-matrix.csv|旧引擎的稠密27B；32K输入/1K输出时，客户端C16，W8A8服务端running采样峰仅6|沿用输入档位和usage审计；客户端在途、running和实际decode批分别采集|
|arm-lab.invalid 的 /home/armuser/qwen-matrix-20261027|当前 ARM 单卡、v0.23.0.post1、35B W8A8、MTP2、图捕获[3]；50格/1500图文请求完成审计|同机历史参考，仍需在0.30重测|
|arm-lab.invalid 的 /home/armuser/graph-ab-35b-20261028|A捕获[3]，B捕获[3,6,9,12,15,18,21,24]；五路同步/错峰、两阶段图文|防止把图覆盖、客户端积压或输出策略的收益归因于专家缓存|

ARM 历史35B对角线每格30请求：

|服务上限/客户端并发|HTTP RPS|E2E P95 秒|TTFT P95 秒|设备采样峰值 MiB|
|---:|---:|---:|---:|---:|
|4/4|0.7571|5.4915|1.0125|58047|
|8/8|1.0078|10.0154|5.3559|58174|
|10/10|1.7489|6.0434|1.5367|58173|

这些结果不是单调的，也不是长期SLA。35B原始JSON/bbox协议合格为0/750，仅去完整代码围栏后684/750；HTTP成功、业务协议与检测精度必须分报。输入同为593 tokens，输出随模型约54–56 tokens，并非固定输出算力测试。

图A/B补充：同为同步到达，E2E P95从414.65秒降到21.28秒，平均客户端待发192.37→1.80秒；同为错峰到达，P95从13.65秒降到2.72秒。分别比较同一到达方式下的A/B。历史10秒截止仅用于回放复现，不自动成为本项目生产SLA。

本轮已对照原始CSV、manifest、audit和汇总；当前35B config/index SHA与10月27日manifest相同。旧x86服务器 ssh 910B 超时，本轮只读其Windows副本，未核实远端终态。

### 可核验证据入口

- 本地根：legacy-docs/development/dev-doc；ARM镜像副本：legacy-docs/vlm-image-relay/performance-matrix-20261027、graph-ab-35b-20261028。
- 远端根：ssh arm-lab.invalid（与arm-lab同机）的 /home/armuser/qwen-matrix-20261027、/home/armuser/graph-ab-35b-20261028、/home/armuser/real-flight-replay-20261028。
- ARM README SHA256：1d75d98b3ffc9989bf3dc44eb19023594b460f30459e291c295d1cc4e6b19dd6；matrix-results.csv：f2f2e5d168e458f15788bc2cd88f81399d1c1552a1e5eaabfc243307e8211f4b；audit.json：be3b5005760bfc4c286cbe781855b443ff0d4326608b3920cf4f78f27c276383。
- 35B config SHA256：93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99；权重索引：375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038。索引相同不替代各分片完整哈希，正式冻结补齐。
- x86 W8报告 SHA256：48b44cf3b75da23462748e7d7083ff5b9adec0ce2e359cc9d0032dbee207c24d；W4报告：1e5f5fa941372d38c64f0c587ce89dad5642e51400befe95e2a802e69617c677。
- 查阅规范：./.agents/skills/openspec-explore/SKILL.md、./openspec/config.yaml、legacy-docs/AGENTS.md（历史资料目录规则）、~/.codex/skills/ops-precision-standard/SKILL.md；此前查阅的npu-arch、ascendc-docs-search、CANNBot runtime_migration/model-infer-profiling见下文参考。

## Goals / Non-Goals

**Goals:** 在单张910B4-1/64 GiB、ARM上，以真实W8A8 MoE证明精确性和净HBM收益，并判定C8/C16是否产生性能或容量价值。对照保持视觉/共享专家计算可用，主要性能结论来自固定输出文本测试，图文回放作回归与应用参考。

**Non-Goals:** 当前不承诺生产SLA、视觉精度提升、任意模型/量化支持或更大模型已部署。INT4另立量化实验，不能从MXFP重解释位模式。ACL Graph/MTP、EP/EPLB、NVMe、Strata原生kernel和独立插件打包均不作为首版前置。

## Decisions

### 1. 固定目标栈，先重建基线

- 镜像 quay.io/ascend/vllm-ascend:v0.30.0，digest sha256:28351d337b7f9367073344240fa4e28d99794d549d577eaf317689950064150a；执行前重核实际镜像与源码。记录arm64子manifest及内置依赖，宿主26.0.rc1驱动与镜像CANN9.2.1配套是E0门禁，不默认升级主机。
- 目标checkpoint为 /home/armuser/.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master；40层×256专家、top-k8、H2048/I512；目标专家W8A8_DYNAMIC，MTP专家BF16。
- 单卡TP=DP=1，MRV2 eager为技术基线；MTP和prefix cache关闭，固定同一dtype及原生量化。性能正式矩阵 max_num_seqs=16、max_model_len=65536、batched_tokens=4096；E0/E1冒烟可先降至maxseq1/maxlen4096/batch512，但不得将其数据混入正式矩阵。
- B0：未修改原版；B1：有补丁但offload关闭；B2：按需补载；B3：热点缓存；B4：有界预取。B1验证默认行为和开销，B0与候选使用同栈/权重/客户端/参数。
- 原版按层CPU权重预取作为可选消融对照；先单独确认该checkpoint、eager及NZ路径能运行，不与专家缓存叠加。它不替代全驻留B0。
- 技术比较按相同eager模式；最终“更快”同时对照0.30上图捕获档位正确覆盖的原版B0，MTP仍关闭以隔离变量。图模式不支持时记录能力与失败；不能拿误配图的旧版当最优原版。未与现网MTP2模式复测前，不宣称生产替换更优。

### 2. 有限槽加精确回退

保留router与原生W8A8后处理/dispatch/GMM/combine，在真实top-k后准备专家、重映射ID，并同步更新dispatch专家范围与分组计数。主机权重自有存储；NPU保留固定槽；拷完权重及全部scale后发布映射；计算完成后才允许覆盖槽。禁止漏算、改路由或用预测替代真实专家。

先验证同步补载；再加LRU/近期频率与独立copy stream/event。预测错误只增加搬运，真实miss必须补齐。一次forward的所有独立必需专家受保护。超过槽数或prefill时使用一个兼容整层池，记录整层回退与字节；布局异构时必须显式区分池或报错，不能误复用。

逐层、分块完成原生NZ准备并释放临时NPU资源，不先完整加载所有专家再卸载。以真实storage/padding/stride验证单专家边界，禁止按逻辑numel推算。共享/视觉专家保留原路径；关闭MTP时不执行其draft，仍记录模型加载器是否保留其权重。

### 3. PR作为参考，按0.30接口重写接入

- Strata本地commit 13eedf55…：参考ExpertCache/ExpertSource、RouterLookahead和routed_stream；不整体移植。
- PR18604参考精确主机存储、固定槽、溢出及失败语义；此前读到659aa338…实现限制A5+MXFP，2026-11-16远端head已为060ee5fb…且改到distributed/expert_transfer目录。正式fetch固定完整SHA并重审，禁止仅移除A5 guard。
- PR12977 head 3bd043df52030ebe2d041376e2f7ff3c9b5a7c1d，基于vLLM0.25.1；参考INT8 NZ、缓存策略与预取，不能直接套用旧量化文件路径。
- 候选新增模块限配置校验、W8A8布局适配、host store、slot/residency、transfer、执行binding及测试。优先Python/torch_npu/ACL已有接口；仅有profiler证据时再扩到自定义device kernel。

### 4. 实验矩阵、样本与统计

主合成矩阵：输入1024/2048/4096/8192/16384/32768 tokens，输出精确1024，客户端C1/C2/C4/C8/C16；C4是锚点，严格大于4的C8/C16是主目标。服务上限固定16，避免每档重启改变图/KV；另做server/client对角线诊断不得混表。

temperature0、seed42、thinking关闭、ignore_eos、无额外重试。冻结完整token IDs；逐条核验usage，避免decode/re-encode改变输入长度。至少两套输入：同领域独特前缀/混合领域；跨请求prefix和图像缓存不提供主收益，专家缓存保留为被测对象。

分阶段控制成本：筛选用每格max(30,5C)请求、1轮；最终选型在全部30格上复测B0和固定候选。主格预先固定为8K/1K、16K/1K的C8/C16，共4格。每个主格每组每轮max(200,20C)请求，至少3轮独立进程重复；按AB/BA交替顺序，独立初始化并分别固定预热；筛选集与验证集不重用。其他格max(30,5C)每轮，同样3轮。预热不计正式样本；专家冷启动成本单报。

输出吞吐=成功且token数校验通过的输出token总数 / 从最早正式请求发送到最后正式请求完成的墙钟秒。报告全部尝试/错误/超时，失败不能静默剔除。TTFT为首个非空内容token、E2E含HTTP后服务排队；TPOT=(末内容-首内容)/(实际输出tokens-1)。原始SSE间隔单列ITL，不能把多token块当单token。P50/P95/P99统一线性插值；P99仅描述，主验收用P95。

每格记录实际客户端在途及server running/waiting时序、调度active decode批大小直方图、抢占/重算、KV用量及分配token容量。主格candidate必须有真实batch>=8的decode执行证据；仅running采样峰不能证明持续批处理。

三轮统计分别列出；以成对每轮比值的中位数判门槛，并要求各轮吞吐比均>1、尾延迟各轮均过门槛。保存每轮ratio范围与bootstrap区间作不确定性说明，不将单轮请求误作独立重复。

### 5. 显存拆成两种公平实验

M1固定KV字节（KV状态dtype/block/混合状态预算一致）、请求、batch、执行模式和可见设备，比较B0与候选。记录驱动空载、加载后KV前、预热后空闲、推理中及含启动峰值；排除没有等到异步释放造成的假差异。权重/专家槽、整层池、staging、KV、图及allocator reserved分别记账，同时报memory_allocated、memory_reserved、NPU进程和设备采样。

执行依赖于2026-11-16经用户确认拆分：E1任务2.4先冻结并验证B0的预算及实际KV/混合状态布局，E3整模候选接入后由任务4.5核对双方实际分配字节、dtype和block完全一致。4.5未通过不得进入E4/E5；本拆分不减少原2.4条件或改变G0–G6验收阈值。

M1净非KV运行峰值按“请求期间同口径设备HBM采样峰值 − 同轮无模型空载HBM − 实际常驻KV与混合状态池字节”计算；独占设备且无其他NPU负载。绝对节省=B0峰值−候选峰值，相对节省=绝对节省/B0峰值，须同时达到20%和8 GiB（8×2^30字节）。权重数字不能替代运行数字。npu-smi目标采样周期<=0.5秒，报告实际周期和峰值下界；另报allocator峰值核对短峰，显存计数出现不一致时先审计，主机RSS/PSS、pinned字节和MemAvailable同步采集。

M2固定总HBM预算（同gpu_memory_utilization，默认0.90），允许候选将省下空间分配给KV，设备总量不降是预期可能结果。必须呈现“专家/非KV减少→KV blocks增加→同工作负载性能/容量变化”的完整证据。初始化/全层fallback/预取等开销全部计入，不通过缩短上下文、减输出或将KV搬CPU混淆收益。

主机MemAvailable不得连续60秒低于16 GiB，不允许swap/OOM或pinned无界增长；60分钟稳定段预热后reserved/pinned峰值对前10分钟平台增加不得超过max(1 GiB,5%)，有界缓存增长单列并说明上限。

### 6. 新设验收门槛与结论等级

以下为本次工程目标，由本轮设计确定，不是历史已测数值或外部生产SLA。正式运行前冻结协议哈希，看到候选结果后不得改主格/门槛；变更必须新版本协议并重跑受影响对照。

|门禁|判据|
|---|---|
|G0正确性|所有搬运字节一致、路由ID/权重保留、miss/回退/错误测试通过；单层同计算形状优先完全一致。形状变化输出FP16 rtol=atol=1e-3、BF16 rtol=atol=1e-2，必须保存最大/均方误差，禁止仅放宽阈值消除失败|
|G1整模保真|至少200条冻结文本prompt、每条32步teacher-forced比较：全部有效logits用rtol=atol=1e-2通过，top1一致率>=99.9%，无NaN/Inf；另测自由生成，但不把自然分叉算位级故障。至少100条固定图文输入作分层logits回归，原始协议/去围栏协议/检测结果分报，协议率下降<=1个百分点。基线协议为0时不能据此宣称业务可用|
|G2显存|M1净非KV运行峰值减少>=20%且>=8 GiB；M2单列KV扩容，不能要求自动KV下npu-smi总量也下降|
|G3吞吐收益|同HBM预算下，4个预设主格至少2格输出吞吐相对匹配B0提升>=10%，且覆盖至少一个C8格；这些格P95 TTFT/TPOT/E2E各<=B0的1.05倍，其余主格吞吐>=0.90倍且三种尾延迟<=1.10倍。同领域/混合领域分别判定，主结论采用混合领域结果|
|G4容量收益替代路线|若G3未过，在冻结8K或16K输入/1K输出及同HBM预算下，满足固定延迟包络、零抢占且有实际decode批达到标称档位的最大测试并发>=B0的1.5倍且candidate>=8；并发扫描1/2/4/8/16，边界不明再加6/12/24/32，双方对齐服务上限。包络在候选测试前定为同模式B0 C4三轮中位P95 TTFT/TPOT/E2E各×1.10，基线在统计中不得为零；需要基线实测上界，候选仅有下界时只报可证明的最低提升|
|G5可靠性|所有正式请求传输与token校验100%通过，无OOM/hang/卡错/静默漏专家；至少60分钟且>=1000请求的C8/C16混合到达稳定段通过，满足主机内存与平台增长限额，生产恢复验证通过|
|G6外部收益对照|宣称“引擎更快/整体收益”需重测调好图覆盖的0.30原版，并按G3或G4相同门槛通过；若只胜同模式eager，则结论限定为“eager技术收益”，不能宣称优于调优原版或现网MTP2|

项目PoC整体达标=G0+G1+G2+G5+G6，且G3/G4至少一项通过。仅G0/G1/G5为功能可行；再过G2但无G3/G4为“仅显存收益”；不因实验完成而把未达目标记为成功。容量路线不等同已部署更大参数模型，后者需另有真实checkpoint实验。

可选业务回放沿用五路每10秒一帧、同步/错峰各300秒、两阶段检测/定位及历史10秒deadline。记录从计划到达时刻开始的E2E（含客户端待发）、语义有效且按时完成的帧/秒和排空时间；不用HTTP RPS替代有效吞吐。不固定生产质量门槛，视觉质量标注与生产SLA不在此PoC内。

## Risks / Trade-offs

- [PCIe同步吞掉容量收益] → E2实测单层miss成本，热点缓存和预取逐一消融；允许诚实结论“只省显存”。
- [并发专家并集接近全层] → 记录独立专家数/槽溢出/回退率，先用整层池保证精确，再考虑分组流式执行。
- [图/MTP对照不公平] → eager隔离验证、调优图原版作为最终对照；未测现网模式时限制外推。
- [历史x86性能高估ARM] → 历史分层并冻结目标机基线，不沿用旧绝对tokens/s或CPU隔离设置。
- [显存节省被KV扩容遮盖] → M1/M2双协议，报告字节账和动态峰值。
- [线程回调或源buffer生命周期错误] → 初版同步与单worker串行，先保证事件顺序，再并行。
- [重复prompt夸大缓存命中] → 主验证用独立混合领域输入；冷热状态及预热token数对齐。
- [基线0协议合格造成虚假质量通过] → 配对logits主门禁，图文协议只作回归，业务可用性不据此通过。

## Migration Plan

E0只读冻结/驱动配套/维护窗口与恢复方案 → E1原版模型与单算子冒烟 → E2单层同步换槽 → E3整模同步与溢出回退 → E4热点/异步/预取 → E5显存双协议与筛选 → E6冻结验证集三轮验收及稳定性 → 恢复原27B服务。

实验使用独立容器和18081，原18080配置/权重/脚本不覆盖，restart=no，独立编译缓存，原始数据新目录不覆盖。停止旧服务仅在已安排独占窗口执行；结束或异常停止明确归属的实验进程，恢复原服务，检查health/models及一次冻结功能请求。实验日志包含UTC时间与Europe/Paris展示，不能按无时区字符串拼接。

## References

- 官方模型：https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/docs/source/tutorials/models/Qwen3.6-35B-A3B.md
- 官方W8A8路径：https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py
- 原生prefetch：https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/model_executor/offloader/prefetch.py
- 官方profiler：https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/profiler/torch_npu_profiler.py
- CANNBot runtime边界：https://github.com/hicann/cannbot-skills/blob/master/runtime/runtime_migration/SKILL.md
- CANNBot采集：https://github.com/hicann/cannbot-skills/blob/master/model/model-infer-profiling/SKILL.md
- CANNBot架构：~/.codex/skills/npu-arch/SKILL.md；官方GroupedMatmul：https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md

## Open Questions

无阻塞需求问题。具体槽数、预取深度及主机pinned分块大小在筛选中选定，最终验证前冻结；驱动兼容、TP1加载与NZ布局是失败可终止的验证任务，不是默认成立的前提。生产SLA、真实检测精度、更大模型和图/MTP优化属于后续范围，需新增验收协议。
