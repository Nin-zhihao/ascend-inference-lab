# Strata → vLLM-Ascend 910B：第二轮优化方案

日期：2026-11-17（Asia/Shanghai）。阶段：问题分析／排查 → 优化改进 → 二次验证。

本轮产物是优化方案和来源核验，不是新性能结果。现有OpenSpec仍为22／31；尚未应用上一轮的待审调整补丁，也未修改引擎或生产服务。后续采用本方案时，应将W4A8适配及实验对照补入变更，保留已完成W8A8记录、原验收阈值和未完成状态。

## 1. 建议路线

优先验证普通INT4权重、INT8激活的 **W4A8_DYNAMIC、per-channel**，先测同模型的W4A8全驻留原版，再决定是否启用专家卸载。缓存改进先减少必须搬运的字节及同步提交，再评估真实router lookahead；无预取的B3作为必备对照。任何预测都不改变真实路由、Top-K或专家贡献。

目标仍是单张910B4-1／arch2201，提高C8／C16性能或有效容量。W4A8是新增的量化分支，W8A8是现有已验证分支。更大模型必须用真实checkpoint另测，不能从空闲显存外推已部署成功。

## 2. 已确认的问题与待排查项

### 2.1 当前实测

以下来自前轮固定KV、1024输入／32输出、C8的短诊断，不满足正式G3的样本量、输出长度、主格和三轮要求：

|混合领域热态|输出token/s|P95 TTFT秒|P95 TPOT毫秒|
|---|---:|---:|---:|
|W8A8原版eager|41.37|0.944|176.91|
|W8A8 B4 64槽|8.74|6.065|805.54|
|W8A8 B4 128槽|14.66|5.297|431.02|
|W8A8 B4 192槽|21.00|5.146|263.87|

证据：`evidence/e4-diagnostic-control-audit.json`、`evidence/e4-diagnostic-audit.json`、`E4.md`。

- prefill或专家并集超槽时，当前`binding.py`每次换层将256个专家全部搬进一个共用回退池。C8追踪中120次层执行共搬90.47GiB；prefill scope约4.313秒，其中回退H2D约3.890秒。真实需求每层平均约210个专家，说明需求过滤有空间，但单靠略过46个未使用专家不足以保证消除全部差距。
- decode中逐专家、逐字段同步提交，host槽处理scope包含H2D。C8追踪slot H2D累计4.254秒，扣除子scope后纯host槽处理约0.218秒，不能把两者都叫“Python调度慢”。
- 当前预测是下一层最近被淘汰专家中的最小ID，不是Strata的RouterLookahead。C8追踪1114次预测，56次useful、1058次wasted，额外3.28GiB搬运；此流量须和同步H2D合计。
- 两类原生设备GMM合计约0.285秒；其与CPU scopes会重叠，不能相加重建端到端时间。应先处理搬运及同步，再判断是否值得开发kernel。

### 2.2 本轮只读环境核验

当前仍是arm-lab，生产`qwen38-27b-vllm`运行。已查模型缓存未发现普通W4A8目录。实验卡PCI地址`0000:03:00.0`的NUMA node为0，当前链路16.0GT/s、x16；宿主未安装`numactl`。这是链路状态，不是H2D实测带宽。

下轮排查需要增加：每个prefill块／decode批的真实独立专家集合、重复搬运字节、连续slot范围、每次copy大小与调用数、准备／排队／传输／等待时间、layer/request/step标识、NUMA位置和CPU占用。按C1/C4/C8/C16、同／混合领域、冷／热态分别看分布。prefill与decode要分别记录，不能用总命中率解释TTFT。

## 3. W4A8可行性及实施边界

### 3.1 已有支持证据

固定vLLM-Ascend源码`c09d3e20b9c45c80b34ae3781440d90904a44023`存在`AscendW4A8DynamicFusedMoEMethod`。它支持ModelSlim和Compressed Tensors；本版本显式拒绝per-group。后处理权重保留打包形式，以INT32承载多个INT4值，同时生成／保留scale、scale_bias，INT32 carrier不等于每个权重膨胀为32bit。实现会走W4A8的GMM1／激活／GMM2路径，不能继续硬编码`QuantType.W8A8`。

官方问题[#10468](https://github.com/vllm-project/vllm-ascend/issues/10468#issuecomment-4707493441)对Qwen3.5 MoE／910B的W4A8、W8A8给出支持回复，是积极证据；相同模型族并不替代本机35B／TP1／具体shape的上板验证。普通GMM最新API文档与框架融合路径的支持范围也不同，不能仅拼接API dtype列表认定完整路径可用。

优先实测当前镜像自带的`grouped_matmul_swiglu_quant_v2`及GMM2。该源码已有ascend910b注册；仍须确认镜像内二进制、scale carrier、NZ、group_list及H2048/I512组合。**当前不能宣称本机W4A8已经跑通。**

来源：[W4A8实现](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/quantization/methods/w4a8/w4a8.py)、[融合算子注册](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/csrc/gmm/grouped_matmul_swiglu_quant_v2/op_host/grouped_matmul_swiglu_quant_v2_def.cpp)、[Ascend官方GMM文档](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_grouped_matmul.md)。master文档只作辅助，不覆盖固定镜像的实测结论。

### 3.2 取得正确权重

1. 首选与当前35B来自同一BF16 revision的普通per-channel W4A8_DYNAMIC，读取quant说明及safetensors header验证真实bit数、对称性、group_size、字段、量化覆盖模块、tokenizer和视觉配置，再下载分片并校验SHA。
2. 官方固定版本[A3 CI配置](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/tests/e2e/cases/models/configs/Qwen/Qwen3.6-35B-A3B-w4a8-A3.yaml)引用`Eco-Tech/Qwen3.6-35B-A3B-w4a8`，但本次ModelScope目录API和文件访问返回404。同一API访问现有W8A8及W4A8-MXFP仓库成功，故普通权重“存在引用，但本次公开获取未成功”，不能认定已拿到，也不等于断言仓库不存在。
3. 当前公开教程中的`w4a8-mxfp`属于950；不要因名称含w4a8就用于arch22。ModelSlim当前[Qwen3.6说明](https://github.com/Ascend/msmodelslim/blob/master/example/Qwen3_6/README.md)的W4A8命令也带`Ascend_950`标签，不能照搬为普通INT4方案。
4. 若普通权重不可取得，从同源BF16 checkpoint重新量化。参考[ModelSlim普通per-channel配方](https://github.com/Ascend/msmodelslim/blob/master/lab_practice/qwen3_5_moe/qwen3.5_moe_w4a8.yaml)，但该配方验证列表是397B，迁至当前35B需要验证adapter、层名及校准。优先仅量化routed experts；router、共享／视觉路径、GDN／attention和KV按冻结方案保留。ModelSlim版本和校准集独立冻结，不在服务容器中升级依赖。
5. 不将现有INT8权重简单截断成INT4，不把AWQ/GPTQ/GGUF/IQ4/NVFP4/MXFP4仅改配置后当成ModelSlim W4A8。缺少BF16或合适校准资源时，记录获取阻塞；W8A8搬运优化仍可独立推进。

先检查磁盘及量化峰值内存；本机约126GiB物理RAM，35B BF16权重本体已约65GiB，不能默认全量加载、校准、派生副本与生产服务可同时容纳。

### 3.3 缓存适配需改的内容

现有`expert_offload/config.py`、`storage.py`、`binding.py`及ModelSlim选择逻辑都限制W8A8。需要量化scheme驱动的adapter：分别声明加载字段、原生后处理、kernel实际使用字段、物理storage/stride/padding、scale载体和量化枚举。W4A8的scale_bias与INT64 scale必须随专家一起保持精确；当前W8A8派生scale和offset清单不能照用。还要审计loader残留参数，避免未使用offset或临时权重继续占用设备内存。

保存原生后处理完成的packed物理字节；热路径不解包／重新NZ转换，不先整模驻留再卸载。依次验证单专家、16槽、目标槽、空组、专家并集溢出、mixed batch和失败恢复。先做到同一W4A8 checkpoint的原版与候选保真，再测收益。

### 3.4 显存预算会改变最优槽数

按H2048/I512、256专家／层、40层，忽略额外padding与workspace，计算每专家INT4矩阵`3*2048*512/2`字节，再计两组INT64 scale及FP32 scale_bias，约1,609,728字节。40层全部routed experts约15.35GiB，共用全层池约0.384GiB。

|每层槽数|专家参数部分净节省估算，已扣一份全层池|
|---|---:|
|64|11.13GiB|
|96|9.21GiB|
|112|8.25GiB|
|128|7.29GiB|
|192|3.45GiB|

这不是G2实测，实际还受workspace、allocator和全量参数清单影响。保留原64／128／192对照，视单层布局兼容性加入96／112作预算筛选。**不降低原8GiB＋20%门槛。** 128／192槽可能只能证明部分技术收益，不能预先承诺G2。

W4A8全驻留是强基线：当前35B很可能已能容纳更多KV且完全没有专家H2D。若它优于缓存方案，应如实选择该部署方案；量化带来的收益不能记作Strata卸载收益。

## 4. 对照Strata：尚未使用的技术

源码基准仍为`13eedf552417a6a791a7d13c6597e24300ee3a09`，外部PR另记状态。

|机制|Strata源码核验|当前候选差距／适用建议|
|---|---|---|
|按真实路由过滤prefill搬运|`include/strata/prefill/routed_stream.hpp`的RouteGate与有限ahead队列，未发布路由时保守，发布后跳过尚未提交且无人使用的专家|当前仍搬全层，优先补上；长prefill可能几乎激活全部专家，不能照搬短prompt收益数字|
|分组流式计算与copy／compute流水|prefill使用ring、copied／consumed生命周期和分组计算|当前整层池加同步边界；先做有界group流水，保留真实token映射，集中原生combine|
|RouterLookahead|`expert_source.hpp/.cpp`用当前层输入预测下一层router，过滤已驻留专家；后台忙则跳过，支持预测质量统计|当前只是最近淘汰ID；先在影子模式评估下一层router预测，对比历史转移预测，并计入激活D2H、CPU／NPU额外计算成本|
|置信度、预算、过期与负收益门控|`warm_scored`含队列压力、deadline、窗口字节预算及useful反馈|原代码用于文件tier，不是现成H2D调度器；迁移其策略，真实miss优先，低收益关闭并周期探测，不无限排队|
|分层驻留和路由轨迹回放|`expert_cache.hpp`含每层配额；`tools/bench_eviction.py`对比fill-only/LRU/LFU-decay/离线oracle|当前已有均匀逐层槽与LRU，缺少轨迹驱动选型；回放必须保护整批必需专家，不能直接用单访问模拟器乐观估计C8／C16|
|host exchange rotation|`docs/EXCHANGE_ROTATION.md`去掉交换时的一次host commit memcpy，要求fully pinned＋GPU mapped|本候选CPU始终保留专家完整只读副本，无需将淘汰专家D2H写回，因此不应机械移植。应优化pageable→pinned staging；不预设支持CUDA mapped指针语义|

来源：[routed stream](https://github.com/Niko1221/Strata/blob/13eedf552417a6a791a7d13c6597e24300ee3a09/include/strata/prefill/routed_stream.hpp)、[RouterLookahead及调度](https://github.com/Niko1221/Strata/blob/13eedf552417a6a791a7d13c6597e24300ee3a09/src/core/expert_source.cpp)、[缓存与逐层配额](https://github.com/Niko1221/Strata/blob/13eedf552417a6a791a7d13c6597e24300ee3a09/include/strata/core/expert_cache.hpp)、[淘汰回放](https://github.com/Niko1221/Strata/blob/13eedf552417a6a791a7d13c6597e24300ee3a09/tools/bench_eviction.py)、[rotation适用条件](https://github.com/Niko1221/Strata/blob/13eedf552417a6a791a7d13c6597e24300ee3a09/docs/EXCHANGE_ROTATION.md)。

## 5. 网络类似问题与可取的解法

以下截至本次检索；PR描述或他机收益只作为调查线索，不是910B实测。

|来源|实际问题与解法|本项目处理|
|---|---|---|
|[Strata #4283](https://github.com/Niko1221/Strata/pull/4283)|prefill提前入队全层导致未路由专家也搬运；限制ahead深度、发布真实路由并跳过未发出项|参考其控制和生命周期；PR仍open，部分机制已能在本地固定源码定位，不等于该PR整体已合并|
|[Strata #1922](https://github.com/Niko1221/Strata/issues/1922)|lookahead竞争CPU可降低吞吐；讨论包含无空闲核与足量核的不同结果|B3/B4必须AB对照，额外预测进程／线程绑定NUMA本地空闲核；没有净收益就关，不能外推报告中的GPU百分比|
|[Strata #4538](https://github.com/Niko1221/Strata/pull/4538)|低收益关闭后的滞回判断可能使预取不再恢复；保留关闭原因和周期retry|门控区分低收益／容量不足，测试重开与过期；作者未确立普适吞吐增益，不能把修复状态机等同提速|
|[Strata #6023](https://github.com/Niko1221/Strata/pull/6023)|慢tier专家阻塞首组，以及逐专家gather／event提交；提出ready优先、按token行数排序、分组gather|本地固定基线之后的open PR，按固定SHA审查；先复用ready-first思想，保持最终位置与combine归约语义，不能直接搬CUDA MMQ|
|[vLLM #41474](https://github.com/vllm-project/vllm/pull/41474)|逐权重memcpy驱动调用累积；用批量异步搬运减少提交开销|参考算法与trace，cuMemcpyBatchAsync是CUDA接口。CANN版本与目标卡是否有可用等价接口须单验；没有时用预分配打包区／少量异步调用，不伪称接口可直接替换|
|[Ascend #21772](https://github.com/vllm-project/vllm-ascend/pull/21772)|MRv2 eager CPU prefetch将NZ专家绑定到ND buffer导致EZ1001；选择Ascend NZ offloader及NPU copy stream|审查其布局保持、stream创建与测试；A3验证及新上游依赖不能直接代表本机910B。现有ACL物理字节方案要保留验证，避免“copy成功”却格式错误|
|[Ascend #15043](https://github.com/vllm-project/vllm-ascend/pull/15043)|为910B补W4A8融合MC2；原路径为非融合MC2／ALLGATHER|仍open；本PoC TP1先走ALLGATHER，无需为此先移植多卡HCCL融合算子|
|[Ascend #18604](https://github.com/vllm-project/vllm-ascend/pull/18604)、[RFC #21476](https://github.com/vllm-project/vllm-ascend/issues/21476)|精确专家卸载、稳定slot、prefill全层池；硬件950、验证量化为MXFP|只参考接口、失败发布和图集成；本次新head已变化，不能视为arch22支持。旧#12977仍基于0.25.1，不直接cherry-pick|

本次还发现[DSpark expert-pool routing #21729](https://github.com/vllm-project/vllm-ascend/issues/21729)：它通过限制部分位置的专家候选集合降低流量，会改变真实路由，并报告少量精度损失；不符合当前精确专家卸载要求，不纳入本轮。

## 6. 三阶段执行设计

### A. 问题分析／排查

**A1 权重与算子门禁**：冻结普通W4A8权重来源／recipe和分片SHA；先用当前镜像做真实shape的打包、后处理、GMM1／GMM2、空组与误差检查，再启动无卸载W4A8原版MRV2 eager。若该组合不可用，记录错误码、调用及trace，继续W8A8传输改进，不以换MXFP或改模型掩盖。

**A2 分离量化、缓存、预测三个影响**：至少建立四条路径：W8A8原版、W4A8原版、W4A8无预取缓存B3、W4A8有预取B4。额外保留前轮W8A8候选供定位。相同槽数用于解释压缩影响，相同HBM字节预算用于性能／容量判定，两种表分别报告。

**A3 搬运微基准**：在隔离维护窗口测试pageable-staged与有界pinned、单块与多字段、同步与异步、同stream与copy stream；块大小建议256KiB至32MiB并包含真实专家大小，另测真实分散目的地址。量清host复制、API提交、DMA和等待，画有效带宽曲线。比较绑定node0与当前默认分配；不先装系统工具或改全机策略。测试逐字节、超时／失败后buffer复用。

**A4 轨迹与上界**：冻结独立训练／筛选／验证输入，采逐层每批独立专家需求。离线比LRU、LFU-decay与Belady上界，加入本批保护、槽溢出、padding及不同层字节成本；若oracle也无足够潜力，应降低该工作负载对缓存算法的期待，优先量化全驻留或明确容量用途。oracle只作离线上界。

交付：W4兼容性及权重可获取结论、真实传输基线、逐层工作集分布、定量瓶颈排序。完成这些后才选择改动组合。

### B. 优化改进

|顺序|具体改动|验证后才能接受的收益|
|---|---|---|
|B1|新增独立W4A8布局adapter，host／H2D／slot始终保留packed INT4，随带全部必需scale及bias|每实际加载专家字节下降；同时报告解包／GMM额外代价与整模量化质量|
|B2|停用当前低质量淘汰ID预取，先形成稳定B3对照；增加需求／预测流量分账|减掉无用预测开销，不能因此省掉必需专家|
|B3|prefill回退先仅填充实际需要的逻辑专家；已驻留可复用或以D2D填入回退池，只为缺失专家H2D，按层epoch／专家有效位防止读旧数据|降低无关及重复H2D；保留原生dispatch和一次combine，作为较小改动先验|
|B4|若B3仍受整层准备阻塞，再拆为当前层内的resident-ready组与cold组；有界两份staging／ring，copy与上一组GMM重叠，展开输出回填原token位置后统一combine|降低等待和峰值；增加GMM调用、D2D／scatter成本全部计入。长prefill可能触及全专家，需靠复用及重叠而非只跳过无关专家|
|B5|预分配描述符和事件，合并专家／字段搬运提交，移除热路径中不必要的layout重验及逐专家全stream同步，保留每个buffer／slot的last-reader和copy-done依赖|减少API调用与同步；若要设备scatter或自定义kernel，先以微基准证明值得扩大范围|
|B6|根据冻结轨迹选择LRU／LFU-decay、热专家准入及逐层不同槽数；总设备字节预算不变，每层保底，批内需求和in-flight保护|真实H2D字节及miss等待下降，不能只看route次数或总cache hit|
|B7|影子模式比较下一层router预测、历史转移和关闭预取；达到正净收益后才实际搬运，使用置信度／deadline／字节预算／低收益关闭及周期探测|记录precision、miss coverage、及时到达率、浪费字节和节约的关键路径等待；路由不改变|

不同时改量化、cache policy和流水再一次性跑分。B1单独对照，B2/B3/B4/B5逐项保留消融；B6/B7只有在对应瓶颈仍明显时再加入。第一轮不改vLLM调度器为跨chunk layer-major：当前混合GDN状态、连续组批和长上下文公平性使其成为单独设计问题。

### C. 二次验证

1. **先区分两种保真**。量化质量比较W4A8与同源BF16／现有W8A8，记录任务得分、文本／图文和协议差异；量化本身不要求对W8A8逐元素一致。业务可接受退化应在运行前用有效质量基线冻结，不能用原始JSON解析0%对0%证明业务达标。卸载精度则比较同一W4A8 checkpoint的原版与候选，沿用G0/G1字节、至少200文本＋100图文、32步teacher forcing、top1≥99.9%、rtol/atol=1e-2、无NaN/Inf及协议下降≤1个百分点；并复验prefill／mixed／溢出／预测错误／copy中途失败。
2. **短筛选后冻结**。先C1/C4/C8/C16的短诊断，用于检查趋势、实际decode并发和失败；合格后按原E4要求40请求／C8、精确1024输出，比较冷热及同／混合领域。64／128／192保留，96／112仅作额外预算点；最终配置、权重、输入、pinned和设备字节预算在正式验证前冻结，筛选样本不复用。
3. **M1显存**。同一W4A8权重、同KV及混合状态、同请求／batch／执行模式，完成三轮净非KV运行峰值。沿用≥20%且≥8GiB；不能拿W8A8原版与W4A8候选之差给“专家卸载G2”记功。加载／运行峰值、driver空载、allocated／reserved、所有额外pool、pinned及host PSS完整记账。
4. **M2性能与容量**。同一W4A8权重、同HBM预算，执行原30格及三轮AB/BA；8K／16K输入、1K输出、C8／C16仍为四个预设主格。同领域与混合领域分报，G3仍至少两格吞吐≥1.10且含C8、尾延迟门槛保留。G4仍须双方边界、冻结C4延迟包络、有效并发≥1.5倍且≥8及实际decode批证据。另报W8A8→W4A8量化整体收益，不混为卸载收益。
5. **G5/G6**。最终选型至少60分钟且1000请求，覆盖C8/C16、取消／错预测／淘汰／资源增长；对照正确图覆盖的W4A8原版。只有eager对照结果时按其结论等级描述，不外推优于现网MTP。每次窗口保留原容器，结束恢复并复核health、模型、冻结请求、配置和权重SHA。

## 7. 下次首先完成的实验包

按顺序做：普通W4A8权重获取／同源量化准备 → 真实单层W4A8 GMM与物理字节检查 → W4A8原版单卡C1/C8 → W4A8同步缓存B3 → 按需prefill与有界搬运消融。先关闭当前淘汰ID预取；真正router lookahead放在后续有证据支持的阶段。

停止某项优化的条件：该项不改善关键路径或增加尾延迟／资源，保真失败，或者原版W4A8全驻留已优于它。报告负结果并保留其他可独立推进的路线。不会因换量化而默默降低门槛，也不会为维持“必须使用缓存”的结论忽略更优基线。

## 检索范围及限制

本次按CANNBot `ascendc-docs-search`先查本地固定代码与文档，再查官方仓库及讨论。技能脚本缺少requests依赖，其官方搜索网关又返回Referer错误／Not Found；通用网页搜索工具返回后端400。已改用GitHub官方搜索／内容API、Ascend官方op-plugin和ModelSlim源码、ModelScope官方目录API实际核验，不把失败搜索写成“未发现相关研究”。没有因此改动服务器依赖。关键来源摘要及查询状态见同目录`evidence/optimization-research-20261117.json`。
