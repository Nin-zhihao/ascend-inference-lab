# W8 技术对齐验证，2026-12-10

设备 x86-lab / Ascend 910B4-1、TP1，B0 镜像 `9bb457f08c8f…`。本记录覆盖基线、阶段算术、CPU 单专家、六字段分页传输。整模 eager P 已通过配对 G1（详见文末）；P/K/H 均尚无正式整模性能验收结论。

| 基线验证 | 证据和边界 |
|---|---|
| Eager | `audit_b0.py` 检查 `b0-eager-w8-statefix.vxbUdO`：33 个 logits 的数据和张量元数据与前一轮冻结的 statefix 输出逐字节相同（其中 32 个已提交）；stock 输出复现差异，修复后短答为 4。C1/4/8/16 各请求与对应单请求相同，decode 实际行数与服务日志一致。|
| Graph | `b0-graph-w8-statefix.m1oX4M/server.log` 记录 full decode 捕获 1–16 桶、每请求 1 行、84.35 秒、0.56 GB；所有桶实际重放。无 MTP。分类延迟、板卡采样峰值及进程 RSS 见 `evidence/b0-audit-v2.json`。此短答回放不作为正式吞吐。|
| 实际布局 | 40 层逐一匹配 6 字段，W13/W2 为 NZ，scale 为 BF16，offset 为 FP32。每专家 3,164,160 字节。真实四档路由/激活归档 SHA-256 `159150151db9bc5ff302556ff8b496953b9c1174835ade4e2a9a7479f69611db`。|

**CPU 验证。** `cpu-int8/run_oracle.sh` 编译独立共享库并校验导出符号，强制原生内部格式，固定 `route-c{1,4,8,16}-00-002.pt`（实际 decode）；`evidence/oracle.6NGJO6/manifest` 为来源清单。CPU 标量读取原始 checkpoint，不重新量化权重；保留通道 scale 的 BF16 舍入，拒绝非零 offset。对照 native dynamic quant、NZ grouped matmul、dequant_swiglu_quant 和第二次 GMM。

| 实际行数 | 唯一专家 | 加权输出最大绝对误差 | 相对 L2 |
|---:|---:|---:|---:|
| 1 | 8 | 0.00012207 | 0.002809 |
| 4 | 8 | 0.00012207 | 0.002197 |
| 8 | 8 | 0.00024414 | 0.002343 |
| 16 | 9 | 0.00024414 | 0.002468 |

四档输入整数、gate/up、SwiGLU 后整数一致；C16 down 最大绝对差 0.00003052。CPU FP32 加权后转 BF16 与原服务输出未逐位一致，均通过 0.01 的绝对/相对容差。层 0 短答的高专家复用不能外推到其他层或正式集。

`evidence/cpu-int8-dot.json`：三种指令路径各比较 9567 行，包含饱和极值、尾部和 checkpoint 投影，整数累加均与 int64 参考相同。`evidence/expert-time.log`：单 P 核 CPU8、真实 C8 首行专家 238，热缓存、预计算权重行和，10 次预热、100 次交错计时，包含输入动态量化、SwiGLU、再次量化和两次投影，不含路由、权重装载、主机往返。标量/AVX2/VNNI P50 分别为 2.655/0.891/0.690 ms，P95 2.804/1.043/0.836 ms，三者输出相同。1.29× 是 VNNI 对 AVX2 的单专家 P50 比值，尚未验证同源浮点对照或 K 服务收益。

**分页回移。** `evidence/55217-chain.txt` 区分 8 个功能/修复提交与 1 个合并提交；`checkout-to-frozen.log` 是从固定镜像 merge-base 到 `787eac48` 的全部 5391 个可达新增提交，不是需要逐一移植的功能。`55217-files.txt` 为相对 PR 合入 main 父节点的净差异，`55217-blobs.txt` 与 `evidence/upstream/` 为从固定树逐项核对过 Git blob ID 的实现参考。

`transport_w8.py` 交换两个专家的六个物理字段，比较结果以 D2H 原始存储逐字节校验为准。`evidence/transport.biOsfB/transport.json`：同载荷 6,328,320 bytes、100 次，sync P50/P95 1.624/2.168 ms，pinned_async 0.654/3.372 ms。计时含主机提交及最后同步；非图、单层，未分解真实重叠。原版 mapped gather 在取 DVA 时因镜像无 `sgl_kernel_npu.operators` 失败；不能把 pinned async 结果标为 mapped。基线和权重不变，图分页、CPU 工作池及混合、等 KV、正式 30 格和 G5/G6 仍待验证。

**CANN 9.0 映射适配。** 隔离分支 `strata/910b-w8-paging` 提交 `12e12193ba30afcf91180ccbecf527aa5ded122d`，见 `evidence/paging-primitives.patch`。本次仅回移工具函数、设备 LRU 和 Triton gather，并提供独立有界映射，不代表模型运行时已接通。`acl_mapped_rows.py` 为单层实验另建页对齐映射，按实际 CANN 头文件用 `aclrtHostRegisterV2(..., ACL_HOST_REG_MAPPED)` 和 `aclrtHostGetDevicePointer` 获取 DVA，等待消费者完成后注销；全模型不得照搬探针的第二份缓冲。

`evidence/transport.OyWC3r/transport.json` 同轮两个专家：sync 1.628 ms、pinned_async 0.516 ms、ACL V2 + Triton 0.896 ms（P50）。六字段原始回读均一致。原版注册路径失败仍单独列出。另在同一进程捕获 gather，原址更新源 ID 和 count=2/0/1/2，四次重放均与预期槽位物理内容一致；图外提供换入计划，未对图重放计时。两专家下 mapped 比异步拷贝慢，必须在真实缺失分布、包含决策和消费的口径复核。

`evidence/transport.YMBy82/transport.json` 把固定上游 `decide_kernel` 和六字段 gather 放入同一张实际 NPU 图。在 3 个真实 checkpoint 专家（0/113/238）、2 槽条件下修改图输入：首次双缺失、全命中、重复冷路由、淘汰后重入、掩码路由。五步 miss 分别为 2/0/1/1/0，逐次核对槽表、重映射 ID、有效权重/掩码和六字段的物理内容，均符合预期。用例逻辑索引 0/1/2 是三个真实专家的局部编号。该图还未包含 GMM 和最终合并，未测服务性能。实验结束 NPU 进程表为空。

## 原生 W8 GMM 图与全命中回退归因

`paged_native_w8.py` 载入层 0 的全部 256 个专家，以 128 个物理槽串接设备 LRU、六字段 page-in、`npu_moe_init_routing_v2` (quant_mode=1)、两次 `npu_grouped_matmul`、`npu_dequant_swiglu_quant` 和 `npu_moe_finalize_routing`。C8/C16 各三个连续真实 decode 步骤分别有 8/12/9、9/19/9 个 miss；同模图重放与全驻留及冻结服务输出在这六步均逐位一致。此实验同进程保有全驻留对照，不能用于 G2。

| 单层工作负载，P50 毫秒 | C8 原分页 | C8 有界 gather | C8 再加快速命中 | C16 原分页 | C16 有界 gather | C16 再加快速命中 |
|---|---:|---:|---:|---:|---:|---:|
| 同轮全驻留 | 0.165 | 0.172 | 0.162 | 0.165 | 0.164 | 0.167 |
| 全命中分页 | 2.294 | 0.225 | 0.190 | 2.345 | 0.271 | 0.215 |
| 冷启动（9 miss） | 3.386 | 3.363 | 3.367 | 3.434 | 3.411 | 3.438 |

记录为 `evidence/ablation.CsNflB`、`ablation.n2IY6f`、`ablation.7PAdNt`。每格预热 10 次、100 个计时样本，计时包含一次图提交与完成同步；冷启动计时前重置槽表，不含重置时间。新增 `compact_page_in.py` 将各字段固定发射的程序数限制至 32，并在设备端按实际 count 分配块。C8 零换入任务独立计时从 1.831 ms 降到 0.054 ms。`fast_decide.py` 在全命中时用并行查询并更新 LRU 时间戳，缺失走上游决策。C8 全命中仍较同轮全驻留慢约 18%，C16 慢约 29%。结论仅限这些同层固定布局；相比原分页的收益不能替代相对 B0 的 G3。

原始分页工具镜像 ID `sha256:d02b06a09579c7c517fd7fb97912f0ce7eb3cfee339e8589d10daebb892cd750`；构建和实际导入路径/哈希在 `evidence/pbuild.GsgoB0`。此镜像只含原始分页工具，以上内核优化经独立只读探针运行，尚未作为整模服务发布。

**CPU 分组与线程。** `evidence/cpusweep.QY22sL/c8.jsonl`：真实 C8 步 3、13 个专家任务；常驻池，按专家处理多 token，已在批次入口完成输入量化；两种模式只改变权重块是否跨 token 复用。共 38 个配置，每格 100 个样本，组合输出与未分组路径一致。单 P 核中位 11.288 → 9.482 ms（1.19×）；最佳 4 P 核分组 P50/P95 5.743/8.882 ms。24 线程默认调度分组中位 14.778 ms。本表含 Python 调度、二次量化和 CPU 合并，不含激活来回搬运，不能与单个权重换入时间直接比较。保留 CPU0 所在物理核给 runtime，纯 P 核最多 7 个物理核；标记 p_and_e 的小线程档实际只使用 CPU 列所示的 P 核。暂未证明端到端 CPU 优势。

`ablation.e6KEZp` 将有效容量降至两槽：C8 的 64 条路由分 32 波，C16 的 128 条路由分 64 波，按原行号恰好合并一次；与同权重原生 B0 最大绝对差 0.00013733 / 0.00015879。注入第四字段提交前失败，拒绝旧 lease 及复用损坏 executor。`timeline.JXeMBS/trace-export.json` 的 271 条事件包括 miss/hit/mixed 三步实际 NPU 执行、各步的 fast_decide、六次 gather、两次 GroupedMatmul NZ 和 DequantSwigluQuant；对应 miss=8/0/12。该时间线为单层计算，不证明 CPU/NPU 重叠。分页优化分支 `2cadef1b2a6630f3fc02d38a74b30f681d98c377`，CPU 原语分支 `bdb9da387d04429c6a01cfe712f872d595deb568`，补丁在 `evidence/paging-fast-hit.patch` 和 `cpu-int8-primitives.patch`。

## 整模 eager 初测及 CPU/NPU 时间线（2026-12-10）

`e5e1gP` 因构建脚本输出路径尾部 CR 导致空镜像参数，实际为 stock + statefix 挂载，已排除。`run_p_eager.sh` 现在强制检查构建目录、镜像 SHA、源码标签与后端，任何不一致直接退出。`XBuOR9` 直接 D2H 到文件映射时 ACL 返回 107017，改为单进程共享 8 MiB 锁页中转；不扩大容器内存限制。

`p-eager-w8-statefix.pPC6r8`（源码 c9e8c369，镜像 cd031e53）40 层全部记录六字段、128 个物理槽，读写的 NZ 文件映射约 30.18 GiB。在相同 517504 KV tokens、16 Mamba 状态槽下，服务就绪时板卡 38324 MiB，B0 52040 MiB；单次就绪差值 13716 MiB 并非 G2 净非 KV 峰值。`cgroup.jsonl` 记录峰值达 48 GiB，其中包含可回收文件缓存，swap 为零。原始 `evidence/p-eager-staging-audit.json` 表明首步 logits 最大绝对差 1.75，前 16 个 token 相同、第 17 个起分歧；短答和单步强制 token 虽正确，整模精度仍判失败。不同生成前缀后的 logits 不用于定位首次精度误差。后续尝试保持原全局排序，分段 GMM 只合并一次。

**异构回放** `hybrid.QfXBR8` 与 `hybrid-timings.json`：C1/C4 的路由频率决定每层 128 个热专家，回放 C8/C16 的第 0 层步骤 3。算术题输入有交集，仅作性能诊断。原始激活和 ID D2H、一个 P 核 CPU VNNI 分组计算、按全部路由回传 FP32、热组原生 NPU 图重放、最终合并均纳入计时。每档 100 个交错样本，输出与 B0 在容差内。CPU 端从 D2H 事件完成后到冷任务完成记录主机时间，NPU 使用 profiler 实际 init、两次 GMM、SwiGLU 和 finalize 区间并集，再求交集；下述交集来自两个单独的 profile 步，非 100 次平均。

| 行数 | 冷路由/唯一冷专家 | 串行 P50 | 并行 P50 | 串行/并行实测交集 | 并行原生 NPU 时间 |
|---:|---:|---:|---:|---:|---:|
|8|2 / 1|1.657 ms|1.494 ms|0 / 64.50 µs|101.25 µs|
|16|10 / 4|4.543 ms|4.335 ms|0 / 47.75 µs|103.75 µs|

CPU 冷组与 NPU 热组有重叠，但并行对串行仅 1.11× / 1.05×，均低于 1.2×；不能据此判定 H 比分页快。H2/H3、不同热度与同路由换入对照仍需验证。

## 全局合并修复与真实服务 C1

`p-eager-build.HEwt1n` 对应源码 `46d2234ad5c3993111d58820f565900595feadda`，镜像 `sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810`。`p-eager-w8-statefix.oVOBV6` 运行时核对了 ModelSlim、FusedMoE、W8 分页层和 GDN statefix 四处文件 SHA。入口默认关闭，只对 TP1/EP1、W8、无投机和 eager 模式开放。先做一次原始 256 专家分发及动态量化，按完整专家边界切分排序后的投影输入，按原顺序拼回未加权路由结果，最后一次性调用原生 finalize。相比按波分别累加 BF16 的失败版，固定 1024 token 请求的 33 份 logits 逐元素最大误差全部为零，32 个已提交 token、强制首 token 和短答相同。见 `p-eager-combine-audit.json`。此结果仅为单条长请求及短答冒烟，不是 G1。

相同 KV 517504 tokens、Mamba 16 槽：B0 就绪 52040 MiB、候选就绪 38325 MiB，单次板卡差值 13715 MiB；候选全程采样最大值 41657 MiB。40 层 × 128 槽实际物理字段合计 16200499200 字节。48 GiB cgroup 触顶，匿名内存峰值 10655064064 字节，含可回收文件页，swap 0，无 OOM，退出码 0。同步换入、文件映射和探针开销很大：此请求用时 37.39 s，禁止把显存差额折算为性能提升。未完成三轮等 KV 与等总 HBM 对照。

复现：在隔离源码上按顺序应用 `paging-primitives.patch`、`paging-fast-hit.patch`、`eager-service.patch`、`eager-staging.patch`、`eager-combine.patch`，以 `build_p_eager.sh` 返回的目录为参数，执行 `P_CHECK_BATCH=1 bash run_p_eager.sh w8 statefix <build_dir>`。需要已有 B0 别名指向已核验的镜像 ID、`check_npu_idle.py`、`b0_observer.py`、`watch_p_memory.py`、`batch_v2.py`、`check_candidate_batch.py` 和冻结 B0 C1 参考；每个派生 run 保存约 30.18 GiB 本地 NZ 映射文件。`archive_p_run.sh` 仅归档实验记录并排除权重。

`p-eager-w8-statefix.etjmvm`：独立进程重复同一源码/镜像，40 层全部 128 槽，明确命中 `acl_sync_mmap`，无备用后端。相同 1024-token 文本的全部 33 份 logits 最大绝对差为 0。批次校验另用冻结短答：C1/C4/C8/C16 各 1/4/8/16 请求全部与相应 B0 单请求逐 token 一致，每档实测三个相应长度的 decode step，非客户端提交数推算。退出码 0，无 OOM，swap 为零。就绪板卡 38324 MiB、运行中采样峰值 41656 MiB；尚非 G2 三轮分项核算。审计见 `p-batch-audit.json`、`p-batch-logits.json`、`p-batch-memory.json`。此结果完成任务 4.4 的整模冒烟，不替代 G1 正式样本。

正式 G1 延用已有 `g1-frozen.json`（SHA256 `6fbbfa7dfce0dbe8a74b81b9cae4ad3010c0d7f135984150581078a27aaac188`），200 个不同 token 输入，100 个不同 JPEG 均与冻结哈希相符。单独运行 B0，保存全部 FP32 词表输出及每步 argmax，候选使用同一图文输入并在记录原始 logits 后强制 B0 下一 token；协议质量额外使用不强制的独立输出。两者严格串行。

## K 服务镜像与组件消融

CPU 支线源码 `a5f3e7e32c14a79d7c0ba47548ada369c7f6bc7c`，镜像 `sha256:d4997f251f417dc578d1ecae5125f51e1ce5f72a3d12b7d2a52b7069b7a4a572`，默认关闭。开启后固定热集合的原生 GMM 与 CPU 常驻池分工处理 TopK，CPU 从同一只读 checkpoint mmap 取原始 INT8，所有层共享 64 MiB 已打包缓存，另有有限数量正在使用的任务。镜像内 `w8_kernel.so` 哈希 `2705a1e8fec265b33155c87c47eadc33a3fa768e2afc7252bcbf0bf8e4e92043`。不挂 NPU 的镜像内检查：第 0 层 C8 共 64 路由与 B0 最大绝对差 0.00012207，P 核 CPU2/4/6/8，13 个专家占用 27,502,592 字节的 cache。仍未进行整模 K 正确性和实际 host/HBM 验收。

结合已有 `cpusweep.QY22sL` 的 1–24 线程矩阵，`k-w8-build.ppVDtT/cost-ablation.json` 补测同一真实专家、8 个 token 的预打包和分组：每次打包 P50 5.284 ms、缓存后 2.937 ms、缓存且分组 1.873 ms。同源 INT8 反量化权重、浮点激活的 FP32 CPU 对照为 2.595 ms，速度比 1.39×，未达 1.5×；与该浮点诊断的相对 L2 为 0.02557，不代替 native W8 的数值门禁。13 个专家的同负载中，4 个固定 P 核常驻池/每轮重建 P50 9.271/12.780 ms。每项预热10次、100次测量；CPU 进程最大 RSS 401096 KiB，含框架及浮点参考。该采样与 B0 正确性任务同时段进行，不能作为空闲整机正式性能。复现脚本在 `cpu-int8/`；源码补丁 `evidence/k-service.patch`。

## 整模图候选构建（尚未上卡验收）

`fixed-ref-server.txt` 记录了服务器独立 bare 参考库的固定 PR tree、merge-base 和原镜像身份。Git 对象来自按固定 SHA 拉取的 partial clone，包含提交和树；实现选取的关键 blob 另有 SHA 核验，原始 `main` 保持镜像 checkout，未将远端移动 HEAD 当参考。已验证的 eager `P` 仍冻结于 `46d2234a` 及原镜像；实际加载模块/后端、无 MTP 和容器身份见 `p-eager-w8-statefix.oVOBV6/runtime-source.sha256`、服务日志、`p-batch-audit.json` 与构建清单。

独立新镜像 `sha256:f6fde5dae662375143fd595bbb2e4ff98c18b6f0fa55df77af66a56b2b76adb8`，源码 `21317b115579f272f439bea400a7257899b0d80e`，启动开关 `STRATA_W8_DEVICE_PAGER=1`。每层只创建一份匿名页对齐主机 NZ 存储，使用 8 MiB 中转写入后就地注册 DVA；每层注册前检查 cgroup 非可回收用量与预留空间。可覆盖的步数按 TopK 路由条数保守限制（128 槽可覆盖 16 行 Top8），设备决策与原生 GMM 无主机回读。超出范围使用已验证的逐波 GMM 单次合并路径，在进入前重置双向页表与时间戳以避免旧槽重放。构建清单、补丁、eager/graph 同后端启动脚本已归档；同后端精度、全模型 host 注册、实际 graph replay、故障和吞吐仍需真机验证，不沿用单层或旧 eager 的结果。

G1 正式 B0：`g1-base.RV1mIk` 已完成 200 文本 + 100 图文，每例 32 步、共 9600 步全词表 FP32 logits；独立重读所有文件校验有限值、长度、每步 argmax、文本响应及图像 tokens。`evidence/g1-base-RV1mIk/reference-verification.json` 与 `identity-audit.json` 为本地索引，约 8.9 GiB 原始参考在服务器。图文协议严格直接解析原始响应为 **0/100**，去 Markdown 围栏后为 **100/100**（仅诊断）；相对基线下降门槛在严格基线为零时缺乏区分力，既不改门槛也不声称绝对质量通过。候选 `g1-candidate.3hVkQW` 通过单卡串行准入后启动，尚未判定配对验收。

## 正式 G1 文本子集已复核

固定 eager 分页候选 `e8c17893`（非图候选），服务器 run `g1-candidate.3hVkQW`，正式 200 个文本 × 32 步已全部完成。`g1_text_verification.py` 逐样本独立重读 B0 全词表 FP32 logits；检查参考 argmax、实际强制 ID、双方 HTTP 响应 32 个 token、候选原始比较计数和有限值。总计 6,400 步 × 248,320 logits = 1,589,248,000 个值，Top1 6,400/6,400，最大绝对误差 0.0，超容差 0。结果 `evidence/g1-text-paired.json`。此时图文部分仍在运行，未判定完整 G1。

性能矩阵输入通过独立内容审计：`evidence/formal-input-audit.json`，两个域各 6 套长短、每套 320 个唯一输入、四个主格每轮 200/320 请求，30 格每域/每方案/每轮 2060 个请求。`w8_service_cell.py` 按客户端收到的 committed IDs 计算 TTFT/TPOT/E2E，归档实际 decode 行数、回放、队列长度和 P95；输入一致和三个边界测试已过，尚无正式服务跑分。`g2_observer.py`、`g2_window.py`、`verify_g2.py` 准备按物理 storage 去重、同工作负载/同 KV-GDN 布局/不同容器及完整请求窗口核算三轮显存；当前不视为已有 G2 证据。调优与保留集采用预先冻结的不同主题/输入 `route-freeze.RAtUN2`，尚未使用保留集调参或产生服务收益结论。

## 调度策略前置验证与 W8 布局门禁

全模型图候选在申请/注册前逐字段验证两侧量化方法、六个字段的形状/stride/dtype、ACL 物理布局、存储偏移、实际字节数、容量边界，以及无 W4 scale-bias。服务器隔离源码 `68f79d38ac6c98705761cb0bf26d12648049f447`；`test_w8_contract.py` 用记录的 40 层布局和人工构造的反例通过。它不能替代新图镜像（`p-graph-build.8wVHIz`）启动时对真实张量的校验。生命周期/流事件等 3.3 其余门禁仍未标记完成。

在既有短答路由上用相同 C1/C4 训练统计初始化各策略，再回放 C8/C16 各 3 个 decode 步、40 层、128 槽：静态热集 demand 58/129 个 expert-layer transfers；固定 LRU 57/132；频率更新 57/126；衰减且每步至多换一项 57/126，另有主动换入 4/15。见 `placement-screen.json`。此结果包括同一步需求可直接保留的乐观下界，不是传输实测，不据此选定正式策略。

混合分支 `da235b59e20ce7b3d072e309d4b5c7326ca53cb7` 包含成本表校验及切换逻辑：拒绝保留集参与拟合、非同一 layer/step 的 P/H 配对及无输出校验的耗时；每档至少 3 个不同 fixture-step 对，每种至少 100 样本。未测档保留显式默认路径，不把模拟测试当作性能数据。实现/测试见 `hybrid_policy_w8.py`、`hybrid-policy-base.patch`、`policy-logic.log`。尚无冻结生产阈值，也未接入服务。

## 混合镜像、传输后端和回滚核验

H 的独立服务分支 `3b59053b9fc989ed3830eee158c921b507c95a29`、镜像 `sha256:e29518d16c8d96451abff11cb203086b00af7f7445487e8f2605fbdd1c35082c`。复用已经验证的 eager P 作为长预填充路径，短步在同一槽表上计算 CPU 冷/NPU 热路由，支持固定 P/H、H0/H1/H2/H3 返回策略；auto 需要身份和配置匹配的非空冻结成本表。此处已构建，未上板运行整模 H，不能推断收益。固定划分的采集及同路由计时由 `continue_cost_runs.sh` 排队，必须先完成 G1 及三种返回方式的验证；将检查数据哈希、P/H 权重、槽位及真实输出，调优/保留集分开报告。

固定图镜像中包 `memfabric_hybrid==1.1.4` 存在，但运行时导入的 `offload` 不导出固定 PR 需要的 `Offload`、`Scene`、`Executor`、`get_dva`，其旧 `OffloadConfig` 只有 device_id 和 size。已核验 Python ABI，未初始化设备或将 Triton 结果列作 MemFabric 的实测。

回滚链：实验 P (etjmvm) 以其记录的容器 ID 正常退出；在无其他 NPU 进程的窗口以原 B0 镜像重新创建隔离服务 (g1-base.RV1mIk)，健康检查 200、冻结 text-000 完成 32 tokens，结束后 NPU 空闲。原实验前没有需恢复的外部服务。再次从不可变 stock + 原 statefix 重建（命中 Docker 缓存），得到与恢复服务完全相同的 B0 镜像 ID；重新计算全部 10 片权重及 config/index 哈希，12/12 一致；原 main checkout 与 stock 镜像 SHA 未改变。核验见 `evidence/rollback-rebuild.fAjT8L/rollback-audit.json`；当前 G1 新实例未被这一审计中断。

H 的固定起点修正：若首批是短 decode，不能让注册的新槽一直为空、把固定 H 意外变成全 CPU。启动时现在按冻结 placement 文件和独立 SHA 将 K 个热专家装入共用槽表，然后才允许策略选择；相同 placement 下 P、H 和 auto 从同一状态开始。最新候选构建见 `evidence/h-w8-build.YHYT4S/`（`source`、`image.id`、`cpu-abi.json`），CPU-only 镜像内 64 路 W8 核心精度最大绝对差 0.00012207，尚未验证整模 H 或切换后正确性。固定 eager P 的 G1 不受此改动影响。

## 超槽 prefill 后的驻留状态、真机图时间线与后续实验

H 分支 `4f5c4c989650746f74f43ca05969447c1e2ab8cd`，镜像 `sha256:bacc30e6372de0d7d1f7593648a34ba1fbdc1effafce26e4a78e961d64aaa910`。固定分波时同步六字段，成功后记录实际槽主，保留末波未覆盖的有效槽；同一专家迁槽时使旧 lease 失效，失败后弃用 executor。避免下一次 decode 把已经在卡上的权重判成 CPU 冷专家。修改只在 H 开启，没有替换正在跑 G1 的 eager P。`evidence/h-w8-build.SvwqQx/` 含补丁、镜像身份、槽状态和故障测试日志；容器内 CPU ABI 在 8 行 64 路由上最大绝对差 0.00012207。结构修复和 CPU 组件已验证；真实长 prefill→decode 的整模收益仍未测。

重读 `timeline.JXeMBS` 原始 trace，`audit_graph_gather.py` 用 profiler 元数据识别设备流及 host 标记，只计算该流上的 1 个决策、6 个搬运、6 个原生算子，不重复计入另一条流上的 NOTIFY_WAIT。C8 各一帧：

| 唯一 miss | 六字段逻辑字节 | 决策 µs | 六次搬运 µs | 其中 W13、W2 µs | 原生 MoE 及 cast µs | 搬运区间有效 GB/s |
|---:|---:|---:|---:|---:|---:|---:|
|8|25,313,280|76.88|2797.31|2771.39|94.60|9.05|
|0|0|24.67|27.77|10.28|95.90|—|
|12|37,969,920|82.88|4079.34|4045.21|101.24|9.31|

以上是单步 profile，非 P50、非链路峰值。字段复制与计算在这条图上串行；两次有 miss 的步中大权重字段占搬运时间约 99%。主机同步范围与设备算子不同，原始归因见 `evidence/timeline.JXeMBS/attribution.json`。

旧 `matched_ph_w8.py` 仅作技术对照（pinned async/eager P 与 graph/1 线程 H）。新增 `service_cost_replay.py` 直接运行上述 H 镜像中的 P/H eager 函数，使用冻结 P 的六字段物理文件、同一组路由、4 个 CPU 工作线程；按 PP/PH/HP/HH 四种顺序，在每个目标调用前恢复相同物理槽、代际与热度。每项 10 次预热、100 次随机交错测量，检查参考输出。`evaluate_service_cost.py` 仅用 tune 建表，同一分档至少 3 个成对 fixture，另报 heldout；运行器校验成本表的镜像、源码、初始热集合和返回模式。四种计时反映固定驻留状态和重复 fixture 的热缓存，不包含整模自然换层及调度器开销。无实测表不得部署 auto。

服务器当前排队的独占阶段：配对 G1 → 三种 H 返回方法回放 → 独立路由与机制对照 → G2 六次启动及图分页、K、H 整模冒烟 → 匹配真实 service 后端的成本采样 → 通过 G2 的 eager P 与 B0 的 13 格快筛。各阶段核验镜像、前置结果和空闲卡；图模式要先通过同镜像 eager 冒烟。快筛输入已用真实冻结数据核验：每格 30–80 个不同输入，固定输出，分开报告端到端已提交 token/s 与客户端中段 60% 窗口的非首 token/s；这些不是 30 格正式结果。后续阶段失败只保留失败记录，不能把排队状态标作门禁通过。

Flash 预算增补：`project_flash_w8.py` 按固定模型元数据和假设的同形 W8 六字段模型重算。43 层路由专家三矩阵 INT8 净重 258 GiB，假设 scale/offset 格式相同约 258.50 GiB；128 槽就需 129.25 GiB，32 槽则为 32.31 GiB。完整映射锁页超过当前 48 GiB 容器预算约 210.50 GiB。即使采用 32 槽且主机只留冷专家，冷专家仍约 226.19 GiB；还需另外预算共享模型、运行时、KV 和转换空间。不同主机后端、存储分页可以改变物理内存需求；上述结论针对当前 W8 实现。未假设 Flash 已验证兼容或具备 Qwen 吞吐。详见 `evidence/flash-w8-projection.json` 及上级 `FLASH-ENTRY.md`。

## 六字段合并、CPU 激活稀疏化和调度机制消融

`fused_page_in_w8.py` 仅接受实际 W8 六字段物理宽度：每个 miss 分为 196 个无越界块，32 个程序遍历，单次 launch 替换六次，零 miss 时循环零次。相同镜像中 **不挂 NPU** 的 Triton 3.2.0 编译获得 Ascend910B4 的 3480 字节 npubin（SHA `931b74889ee6dcdea58bd916195891fdcce5bb96ac2152655f38a5afddf06041`）。该版本的 A2 最终编译阶段强制查询芯片型号；离线驱动仅为编译进程显式提供型号，二进制未加载到设备，也不作为正确性证明。硬件运行将重新常规 JIT。`run_fused_gather.sh` 先用六组独立随机物理行进行图内字节检查，涵盖槽交换、漏拷 offset 和零 miss；通过后以固定 C8/C16 三个真实路由比较六核、单核和全驻留的 hit/mixed/cold P50/P95。每条件预热 10 次、各 100 次交错计时，重置及预加载在区间外。融合作为单层实验，不改变已冻结的整模图候选。

`evidence/cpu-sparse.LjOLCQ/result.json`：当前服务会对整个输入批次一次性量化，严格 Strata 式的「只量化有冷路由的 token（每 token 一次）」单独试验。4 个固定 P 核，在同一冷专家、同一缓存条件下 10 次预热、100 次交错测量，CPU 冷组输出逐元素一致。C8 第 0 层 2 条冷路由/2 个 token，中位 421.16→537.53 µs；C16 10 条冷路由/6 个 token，2483.39→2651.36 µs。全冷 C8 中位 8965→9394 µs，C16 16796→16804 µs。本实现的索引、筛选与聚合抵消省下的动态量化，**不提升至服务候选**。全热时 CPU 单独调用可提速，但已实现的服务直接跳过 CPU。测量与 G1 精度工作重叠；不作为空闲整机成绩。

`replay_crosslayer_w8.py` 在训练路由上拟合同一 token 在相邻层的专家关联，仅用可见的上一层路由预测下一层，错猜也收费。旧样本共 3 步/并发且输入有交集，仅作机制诊断。C16、128 槽、每层最多预测 1 个：按需换入从 132 降至 127，主动换入 17 个，下一层用到 2 个，至淘汰或样本结束时累计用到 5 个；总传输从 417,669,120 增至 455,639,040 字节（+9.09%）。该冷行预测未被计为节省时间。独立 heldout 采用同一算法计数。`replay_global_rebalance.py` 区分此前每层每步的 decayed_bounded 与 Strata 批窗口源逻辑：全局 8 swaps/32 decode 次，prompt 后另有 2048 全局额度，只对遍历的层做 0.5 衰减。另采 tune/heldout C8、C16 各 72 个输出，跨两次边界；独立存储，不混用原 8-token 成本集。模拟只报告冷路由、付出的物理行字节和实际使用率，不宣称异步搬运已隐藏。

`evidence/memfabric-loader.fUXevG/report.json`：冻结 P 图镜像内实际的 MemFabric 1.1.4 包，其旧 sparse-copy wrapper 还依赖 `libmf_hybm_accoffload.so:AccOffloadSparseCopy`。动态加载器无法解析，受检安装目录没有此文件，`MEMFABRIC_HYBRID_EXTEND_LIB_PATH` 未配置。1.5 风格的 `Offload/Scene/Executor/get_dva` 也不在 Python ABI 中。当前环境将其列为**后端不可用**，不计为 Triton 的性能，不以错误地址尝试提交。

`evidence/g6-env.WMSDmG/`：两份实际镜像的已安装版本为 vLLM-Ascend 0.23.0.post1（CANN 9.1.0 目录）及 0.30.0（CANN 9.2.1 工具包），不是 W8 SGLang 的 CANN 9.0.0 栈。`mtp-header.json` 检查第 9 片 safetensors 真实类型：785 个 MTP 张量全部 BF16，共 1,689,281,536 字节。新增全驻留 SGLang 的 eager + MTP2、graph + MTP2 独立检查：target ModelSlim、draft unquant、NEXTN 2 步加验证 token 共 3 行，graph 请求桶 1..16。运行时逐请求检查实际 proposed(=2×verify)、accepted、committed 与 B0 输出；不将请求桶写成底层 token 行的实测值。仅在 G2 后单独启动，不改分页 G1/G2。

**冻结 eager P 的正式 G1 已通过。** `evidence/g1-candidate.3hVkQW/paired-verification.json` 由独立 verifier 回读 B0 原始浮点词表、检验冻结样本与候选逐步记录。200 条文本 × 32 步及 100 条图文 × 32 步，248,320 词表，共比较 2,383,872,000 个 FP32 数值；9,600/9,600 Top1 一致，所有步最大绝对差零，无超差或非有限值。100/100 图文自由生成原文与 B0 完全相同。两者严格协议均为 0/100（模型额外输出代码围栏），去除围栏后均 100/100，仅作诊断。因此相对精度及协议下降门槛通过，不能表述为满足严格 JSON 输出的业务要求。该结论仅限 `e8c17893…`、128 槽、eager、MTP 关、原 W8；与其他镜像不共享验收。逐例哈希：`paired-detail.json`。

**H 返回消融。** `evidence/returns.zqg549/c8.json`、`c16.json`。同一真实层和路由，1 个 CPU P 核、NPU 热组 graph，10 次预热、100 次交错计时，包含激活 D2H、计算、返回、加权和同步。

| C | 模式 | H2D 字节 | P50 毫秒 | P95 毫秒 |
|---:|---|---:|---:|---:|
|8|H1 全路由 FP32|524,288|1.572|2.098|
|8|H2 有效冷路由|16,392|1.779|2.107|
|8|H3 CPU 按 token 聚合|65,536|1.477|2.562|
|16|H1 全路由 FP32|1,048,576|4.272|6.262|
|16|H2 有效冷路由|81,960|4.395|5.798|
|16|H3 CPU 按 token 聚合|131,072|4.203|5.660|

H1/H2/H3 在这两步均通过与 W8 B0 的逐元素容差。H3 的 64/128 KiB 是此实验的返回量，不是 Strata 默认值；C8 的 P95 比 H1 差约 22%，C16 的 P50 改善约 1.6%。保留 H1 作正式比较的默认路径，不能按最小传输字节宣称 H2/H3 赢得整模吞吐。

**六字段合并已上板验证。** `evidence/fused-gather.FxPJib/`：真实 910B4-1 的 5 次图重放逐字节校验六字段 × 五个目标槽（每次 15,820,800 字节），包括两次无 miss。随后真实 W8/NZ、原生 GMM 和最终合并均与同层 B0 对齐。六核/单核在相同路由和初始槽状态、100 次交错试验的 P50 如下：

| C | 状态 | miss | 原六个 gather | 单个 gather | 全驻留 |
|---:|---|---:|---:|---:|---:|
|8|全热|0|231.66 µs|203.70 µs|164.31 µs|
|8|混合|12|4.394 ms|4.384 ms|0.196 ms|
|8|冷启动|9|3.330 ms|3.319 ms|0.193 ms|
|16|全热|0|252.44 µs|226.54 µs|173.36 µs|
|16|混合|19|6.949 ms|6.948 ms|0.205 ms|
|16|冷启动|9|3.454 ms|3.433 ms|0.201 ms|

全热减少 28/26 µs，分别 1.14×/1.11×；对全驻留仍慢 24.0%/30.7%，未过 5% 筛选线。有 miss 时仅快 0.02–0.62%。因此保留已验证原语及其单独补丁 `c8a006f3c`，不改当前服务候选；下一优先项是减少实际搬入字节和比较真实路由上 CPU 冷算/分页的交界，而非继续将固定启动节省外推到冷路径。

独立新路由已采完并封存。详见 [W8 分配/交接/预取的真实路由对照](W8-PLACEMENT-RESULTS.md)。冻结源：`p-graph-build.Pm1EBE` 为首步页表交接，`p-graph-build.r7pOLt` 加入只读、SHA 绑定、总量及图覆盖均受约束的分层槽表，`p-graph-build.T9dSBp` 在独立 eager 开关上加入全进程共用的事件保护双缓冲（6,328,320 bytes），每条专家行仍按六个原 W8 字段传输。旧 P 和 B0 没有替换。

**上板交接结果及异构分界。** `evidence/handoff-device.HbLAlJ/audit.json` 汇总 5 层 × C8/C16 的实际交接：设备运行真实 W8、同一组路由、同一 decode 激活，prefill 激活使用固定种子。完成 10 次 reset/交接的成对验证，原生全驻留 prefill/首步 decode 输出逐元素相同，正反页表和六字段实际物理字节一致。设备实际 miss 与此前保留集回放预测逐层相同；首步的单次同步计时不能解释稳态吞吐。完整 40 层的行数变化仍为回放推算。

`evidence/costs.rPn7yt/mechanism-summary.json` 对 60 个成对 fixture 重新检查输入哈希、量化输出容差、实际搬运字节、全部 12,000 次计时记录和中位数。单 P 核 CPU 冷组加 NPU 热组图，在采样的 1–25 个唯一冷专家、2–99 条冷路由内，没有胜过相同初始驻留下的 pinned 分页（0/60）。C8、C16 保留集分别为 3.469 vs 10.984 ms、4.164 vs 15.377 ms（分页 vs 异构，中位数的中位数）。不能拿该负结果替代四线程真实服务的交界判断。图见 [单层分页/CPU 异构分界](evidence/costs.rPn7yt/mechanism-crossover.png)。

G2 首次 B0 (`g2-base.iVSGXk`) 因观测器在测量窗口引用已启动容器没有挂载的 Python 模块而出错，该次不计入三轮。已将 worker 模块取证改为自包含；后续脚本原子替换，重新创建全部六个服务进程，不复用失败试验的窗口。`eager-ring.2dvskZ` 的回放驱动误用了另一个分支的槽位测试工具 API，尚未产生计时；改用候选现有接口并在下一候选启动前独立重验。不将这两处实验工具故障归因于模型或硬件。

## 三轮 G2：资源数值可复现，整组验收失败

在同一 910B4-1、相同 W8 checkpoint、48 GiB 主机上限、无 swap、相同 KV/GDN 物理布局下，新建 6 个进程，按 AB/BA/AB 运行。C8 各请求均为相同的 1,024 输入、64 个已提交输出 token。两版各次运行的 KV 均为 10,601,103,360 字节，GDN 均为 559,841,280 字节。

| 轮次 | B0 板卡峰值 MiB | 分页板卡峰值 MiB | 净非 KV/GDN 降幅 | 相对降幅 | 逐 token 完全相同的请求 |
|---:|---:|---:|---:|---:|---:|
| 1 | 52,658 | 38,942 | 13.396 GiB | 35.54% | 3/8 |
| 2 | 52,658 | 38,942 | 13.395 GiB | 35.53% | 2/8 |
| 3 | 52,658 | 38,942 | 13.395 GiB | 35.53% | 1/8 |

显存数值达到 8 GiB 和 20% 两个门槛，但三组的 output_digest 都不相同，**原 G2 未通过**。若比较 B0 自身的三个独立进程，三种配对也分别只有 0/8、0/8、2/8 个请求完全一致。部分请求从首个 token 即不同；不能用后续不同前缀的 token 总差数判断是分页算术导致。串行 teacher forcing 的 G1 仍是独立的通过记录。原始明细和审计打包见 [G2 逐请求诊断](evidence/g2-series.Llo3My/pair-audit.json) · [六次资源与请求原件](evidence/g2-series.Llo3My/audit-pack.tgz)。

后续受控试验保持相同 prompt、并发、输出长度及资源预算，使用固定请求 ID 的有序批提交，额外记录每步 req slot、序列长度、原始 top2 及其分数。增加独立 B0 复跑：若 B0 不能逐 token 自复现则停止该比较并保留首差；若可复现，再以全新的六个进程按 AB/BA/AB 配对，不将新试验冒充旧自由到达条件的通过。未确认归因前不报告整模提速。

## CPU INT8 整模：请求成功不能替代 logits 验收

`k-eager-w8-statefix.MerY7R` 已退出，40 层均登记了固定热槽和 CPU VNNI 后端，服务日志记录了实际非零冷路由及 FP32 返回。冻结短答在 C1/C4/C8/C16 的 29 条结果均与 B0 对应单请求完全相同。冻结 1,024-token prompt 生成的 32 个 token 也全部相同，因此其 33 份逐步 logits 始终有相同输入前缀，可以比较。首步最大绝对差 1.6875，226,926/248,320 个元素超出 `abs_delta <= 0.01 + 0.01*abs(reference)`；33 步共 7,206,030 / 8,194,560 个元素超差。此观测可否决精度晋级，但不是一次完整 G1 套件。相同审计器回读冻结 eager P 对照，33 步均通过。单条长请求包含诊断探针，不能作为 K 吞吐成绩。

独立 oracle 将取真实路由、原 W8 物理权重，对比全 NPU 单次合并、全 NPU 分组合并、CPU 冷组加 NPU 热组，以及 CPU 冷组经统一原生合并；只有单次原生合并对照复现 B0 输出，才可归因于其他分支。暂不将该 K 镜像晋级，不将单层算术的容差结论替代整模结论。[同前缀 logits 核验](evidence/k-eager-w8-statefix.MerY7R/free-prefix.json) · [C1/C4/C8/C16 批次](evidence/k-eager-w8-statefix.MerY7R/batch-summary.json)

有序批次 G2 的首个全驻留服务已启动（系列 `g2-series.pKdi7x`）。固定八个请求 ID 与提交顺序，另外留存每个实际 forward 的 ID、请求槽、位置及原始 top2。复跑前不预判原先 B0 漂移的原因。

## CPU 冷专家：把投影误差与分组合并误差分开

真机实验 `k-split-oracle.96bb39` 使用保留集 C8/C16 各 5 层，同一输入、路由、物理权重和输出参考。控制组：仅 NPU 投影，保持每路 BF16 输出并调用一次原生 finalizer，245,760 个输出元素全部与 B0 相同。只改变冷热合并，仍由 NPU 投影，两组分别加权再相加时已有 77,264 个元素不再逐位相同，最大绝对差 0.0078125。换为 CPU INT8 冷组并继续拆分合并，差异元素为 78,085；改为冷热一起原生合并后为 1,490（最大绝对差 0.00048828125）。CPU 冷组投影自身在 690,176 个路由输出元素上有 3,536 个不逐位相同。这十个单层 decode 样本均未越过 0.01 容差，不能将其差异百分比解释为整模 logits 误差占比，也没有测到长 prefill 的贡献。

独立 K 修复候选 `03e5f6d38166882c77255130556a85db6636588d`，镜像 `71cf843da8f8…`：保留冷、热路由的 BF16 输出，以原 token 和 rank 放回，再用原路由权重做单次 native finalize。全热时保持原 native 路径，全冷不启动热 GMM。新版本还需通过整模 1K prompt 同前缀 logits 和之后独立 G1，不沿用单层或旧 K 数据。[算术与合并对照](evidence/k-split-oracle.96bb39/summary.json) · [可复现补丁](evidence/k-w8-build.ePVlZf/native-joint.patch)

有序批提交的两个独立 B0 进程 `lzyRUH`、`RGooXf` 实际均完成 8×64 tokens。66 个 forward 的模式、请求 ID、位置与槽号完全一致，512 个已提交 token 完全相同，满足进入候选配对的前置条件。它表明受控条件下可以自复现，不足以单独证明此前自由到达漂移的原因。[独立 B0 对照](evidence/g2-series.pKdi7x/base-self-check.json)

## 受控 C8 显存配对与时间窗口

固定请求 ID、槽位及提交顺序，首对新进程 B0 `RGooXf` / 128 槽同步分页 `zDpHJ6` 均提交 512 个 token，66 次 forward 的调度与 top2 记录哈希相同。相同 KV/GDN 下，净非 KV/GDN 从 37.691 GiB 降至 24.297 GiB，减少 **13.395 GiB（35.54%）**。测量窗口内进程 RSS 峰值（多进程求和）从 14.93 增至 43.70 GiB；候选 cgroup 的 lifetime memory.peak 触及 48 GiB，包括可回收文件页，swap 为零。

同一带 top2 和内存采样的窗口，512 个已提交 token 分别耗时 30.438 和 102.019 秒，即 B0 16.821、同步分页 5.019 tok/s（−70.16%）。这组配对已排除输出长度、输出内容和本次实际批次差异；开销归因与 G3 吞吐仍需无探针、独立进程的服务压测。原自由到达数据和本次固定批次分别保留。[有序输出与前向审计](evidence/g2-series.pKdi7x/first-pair.json) · [实际资源与窗口耗时](evidence/g2-series.pKdi7x/first-pair-resource.json)

### 三轮 G2 结论与 decode 分段

有序 AB/BA/AB 的六个独立进程全部完成。在额外 B0 自复现检查以外，每个进程提交完全相同的 8 × 64 个 token，66 次 forward 的请求、位置、槽位、原始 top2 和分数均逐字节相同。固定批提交条件下，128 槽同步 eager 分页通过 G2 的 ≥20% 且 ≥8 GiB 门槛。

| 轮次 | 基线 / 分页板卡峰值 MiB | 净 HBM 节省 GiB | 降幅 | 基线 / 分页，诊断窗口 tok/s |
|---|---:|---:|---:|---:|
| AB | 52,654 / 38,938 | 13.39453 | 35.537% | 16.82 / 5.02 |
| BA | 52,654 / 38,938 | 13.39551 | 35.539% | 16.98 / 5.23 |
| AB | 52,654 / 38,939 | 13.39453 | 35.536% | 16.81 / 4.84 |

40 层六字段实际物理存储合计从 32,400,998,400 降为 16,200,499,200 bytes；第一对余下的非 KV/GDN HBM 从 8,069,939,200 增至 9,888,169,984 bytes，解释了毛节省与净节省的差距。同步 eager 在主机维护槽位及其世代，未创建设备图页表或捕获图池。源实现全进程共用一块 8 MiB pinned staging，各层的 NZ 原始行保存在文件 mmap。Linux 进程 Locked/VmLck 读数为零，不能据此推断驱动的全部物理锁页。测量窗口内进程 RSS 峰值 B0 为 14.92–14.93 GiB，候选为 43.67–43.75 GiB。三轮 swap 均为零。

固定 C8 时，取相同的 64 条 decode 调度日志中第 17–48 条，以等批步长计算调和平均，再按三轮取中位。B0 为 **79.47 tok/s**，同步分页为 **21.99 tok/s**。从请求开始到首条 C8 decode 日志的时间中位分别为 **23.95 / 75.13 秒**，包括 prefill、调度及首次 decode；首尾 decode 日志时间跨度中位分别为 6 / 27 秒（日志时间戳精确到秒）。前段与 decode 均有开销。正式吞吐和 P95 仍以无 logits 探针的服务实验验收。

[六进程 G2 资源核验](evidence/g2-series.pKdi7x/result.json) · [逐轮提交速率](evidence/g2-series.pKdi7x/observed-rates.json) · [decode 日志分段](evidence/g2-series.pKdi7x/decode-intervals.json) · [原始日志与复算脚本](evidence/g2-series.pKdi7x/ordered-g2-audit.tgz)。归档经 SHA256 核验，已在 Windows 从归档独立重算三个结果文件，数值逐项匹配。

## 失败换入与 MTP2 整模检查

受控 G2 使用的原始同步分页镜像 `e8c178936cfb` 完成 8 个设备用例。重放第 0、10 层的真实 W8 物理权重，固定 2 个槽，测试全命中、单 miss、重复路由、来回切层和 4 个专家超槽。7 个产生输出的用例，与相同原生 W8 算术的对照逐元素相同，逐槽 D2H 读取六字段做字节核验。在已占用槽完成前 3 个字段复制后注入异常，执行器拒绝输出并拒绝后续租约；重新创建后六字段和输出恢复一致。该检查为有控制流的故障注入，在真实 NPU 上执行实际 H2D，不模拟硬件永久损坏。[原始用例结果](evidence/eager-fault.LADW8d/audit.json) · [探针](eager_fault_device.py)

全驻留 eager MTP2 首次启动成功。冻结的 1K prompt 运行了 15 次验证、提出 30 个 draft token、接受 17 个、实际提交 32 个。与非 MTP B0 在前 8 个 token 完全相同，第 9 个首次分歧（17 → 22）；B0 同一前缀的原始分数为 19.375 与 19.125，前两名相差 0.25。仅有 B0 该步 logits，现有数据无法区分 target verify 数值差异与拒绝后状态更新差异。启动实测 max_total_num_tokens=257024，进一步比较 MTP 资源时需重新核对物理 KV/GDN 布局。此 MTP 配置未通过基线一致性，未晋级 graph+MTP 性能参考。独立的分页、CPU 工作继续。[真实草稿计数](evidence/mtp2-base-eager.BWeOmo/mtp-results.json) · [MTP 请求原件](evidence/mtp2-base-eager.BWeOmo/frozen32.json)

## 原生合并后的 K 整模精度与真实 prefill 归因

全驻留参照与 K 修复候选在固定 1K prompt 上共享前 8 个生成 token；第 9 个 B0=17，K=22。首步 logits 最大绝对差 1.8125，234,184/248,320 个元素超差。只在实际输入前缀相同的前 9 步计数，1,943,454/2,234,880 个元素超差；其后 24 份 logits 不作同前缀比较。C1/C4/C8/C16 的 29 个短答都通过，仍不足以准许该 K 进入服务性能验收。[同前缀精度](evidence/k-joint-check.51028Q/prefix.json) · [短答](evidence/k-joint-check.51028Q/batch-summary.json)

用固定 B0 重新采集这条 1K 请求第 0、10、20、30、39 层完整的真实 hidden states、Top-8、路由权重与 MoE 输出。在修复 K 镜像中对每层固定输入，依次控制 32 行分块、Top-1 展开后统一合并、热专家槽重映射与冷热分组。五层共 10,485,760 个输出元素，全 NPU 的四项对照均逐位相同。仅将冷组改用实际 CPU INT8 后，39,020 个元素与对应 NPU 冷组输出经合并后的结果不同（0.372%），最大绝对差 0.0024414，无元素超过单层 0.01 容差。每层注入冻结的 B0 激活，故这些结果定位了被抽样层中差异的来源，未量化跨层累积或路由改道的占比。后续分阶段回放将分别替换输入量化、gate/up、SwiGLU 再量化及 down 的输入。[五层结果](evidence/k-prefill-diagnosis.Viku4b/layers.jsonl) · [输入 SHA](evidence/k-prefill-base.Gkm0el/fixture-sha.json) · [控制实验](k_prefill_replay.py)

## 36 层注册映射与双缓冲的整模结果

总槽数固定 6,400，其中前 4 层各 256 槽，余下 36 层注册约 27.16 GiB 的主机 W8 存储。eager 实际观察到 C1/C4/C8/C16，29/29 短答、32 个冻结 token 均一致，同前缀 33 份 logits 最大绝对差为 0。容器 memory.peak 38.45 GiB，swap 为零。另一个带 128 槽和 2 个 pinned staging 缓冲的 eager 镜像也完成 40 层运行，33 份 logits 与 B0 逐元素相同。两者各有独立镜像和冒烟证据，未继承原同步 P 的正式 G1/G2。[分层槽位与内存](evidence/host-budget-service.mDOeK7/eager.json) · [冻结 logits](evidence/host-budget-service.mDOeK7/eager-prefix.json) · [双缓冲运行证据](evidence/ring-service.nSve6l/ring-smoke-result.json) · [双缓冲 logits](evidence/ring-service.nSve6l/ring-prefix.json)

同一 6,400 槽配置的 graph 进程在第 25 层注册前停止。实测可用余量 3,667,689,472 bytes，小于 810,024,960 bytes 的新映射加 3 GiB 运行保留。失败发生在捕图前。首个回收试验在创建容器前退出，未产生回收或重放结果。再次试验保留相同镜像、槽表和保留量，仅在该隔离容器启动阶段尝试用其自身 cgroup 的 memory.reclaim 回收缓存并记录实际余量。[首次 graph 日志](evidence/p-device-graph-w8-statefix.SIpD2e/server.log)

超槽 prefill 仍逐行逐字段执行同步 H2D。隔离补丁 `6bfd13260503a6b7d9d93fdceec5624a0cb8be9c` 使用已有注册且只读的六个源字段，把每波连续、实际命中的专家合并成物理连续传输，在消费流提交异步 ACL copy。构建已完成，默认关闭；不改变现有候选镜像。需在相同真实 prefill 对照输出、六字段 D2H 物理一致性、页表交接和 100 次成对耗时后再决定是否晋级。[补丁](evidence/p-graph-build.ZSyG9l/registered-wave.patch) · [实验程序](registered_wave_ab.py)

固定 H1 的首次整模诊断（1K → 32）已经完成。prefill 使用分页，第 0 步 logits 与 B0 逐元素相同；首个 decode 步已有 191,577 个元素超差，最大绝对差 0.5。前 16 个提交 token 相同，第 17 个首次分歧（11699 → 4090）。C1/C4/C8/C16 的 29 个短答全部相同。固定 H1 未获精度晋级。当前正在运行的四线程实机服务路径回放仅用于识别机制与分界。在已完成的第 0 层 C8 三条独立保留路由，7、15、19 个不同冷专家时，同步分页 P50 为 9.38、19.61、24.90 ms，四 P 核 CPU 冷组加 NPU 热组为 5.01、7.96、10.13 ms，分别快 1.87、2.46、2.46 倍。各项来自同一初始驻留、同一真实激活的 100 次成对测量，报 PP 与 HH 稳态比较，另有 PH/HP 原件；对手是同步 mmap 分页。尚不能将其推广为四线程对最佳异步分页、整模吞吐或动态策略的收益。[H1 同前缀精度](evidence/h-eager-w8-statefix.XQvItl/h-prefix.json) · [7 个冷专家](evidence/service-cost.GOjrWV/heldout-c8.l00.s001.json) · [15 个冷专家](evidence/service-cost.GOjrWV/heldout-c8.l00.s002.json) · [19 个冷专家](evidence/service-cost.GOjrWV/heldout-c8.l00.s003.json)

## 四线程异构与冻结策略的完整保留集结果

60 个固定 fixture 均已完成，每个 fixture 的 PP、PH、HP、HH 各有 100 次正式计时，共 24,000 次。校验源文件、初始槽、CPU 线程数及计时分位数后，固定 H1 对同步 mmap 分页在 C8 和 C16 保留集均赢 15/15，成对中位加速分别为 **2.33×、2.16×**。C16 调参集有两例分页更快，所观察的性能边界与每个专家复用的 token 数有关，不能仅按并发做 CPU 切换。

将 60 条输入与另一轮已完成的 pinned async 分页回放按 fixture SHA、初始热集合、冷路由数和唯一专家数逐项配对，四核 H1 没有一例比该分页结果快。C8/C16 保留集的 pinned 总耗时分别为 H1 的 53.7%、49.0%。这是跨实验匹配，对手的拷贝、热路径和计时工具不同。应在同一服务内重新配对后才能确定最终后端；两个结果共同说明，以慢的同步分页作为唯一对手会高估 CPU 路线价值。

仅用调参集冻结的查表策略产生 3 个有足够样本的桶。保留集 30 条路由分别从 P/H 进入，共 60 种前态，只有 4/60 落入已测桶，其余走默认分页。两种前态合计，最优固定 H1 / 所选策略耗时比仅 **0.440×**，未达到 1.05×。不将该策略部署为正式候选，不在本保留集上更改桶界。这一分界图与验收吞吐口径不同。[完整计时归档](evidence/service-cost.GOjrWV/service-audit.tgz) · [单层对比分界图](evidence/service-cost.GOjrWV/service-crossover.png) · [动态选择分数](evidence/service-cost.GOjrWV/frozen/heldout.json) · [匹配 pinned 对照](evidence/service-cost.GOjrWV/matched-pinned.json)

针对上节 1K prefill 的 14,523 条真实冷路由，逐阶段替换：10,485,760 个 BF16 输入元素量化后，CPU 与 NPU 的 INT8 有 168 个相差 1；5,120 个 token scale 有 291 个不逐位相同。将两端输入统一为原生 INT8/scale 后，gate/up 投影仅 45/14,871,552 个 BF16 元素不同，使用全 CPU 输入时为 108,276 个。给 SwiGLU 输入相同的原生 gate/up 时仅 8/7,435,776 个 INT8 激活不同。Down 投影使用原生输入时仅 117/29,743,104 个输出元素不同，整条 CPU 链为 621,296 个。即便将 down 替换回原生 NPU、但保留 CPU 产生的激活，仍有 621,192 个元素不同。输入动态量化及其向下游的传播值得优先处理，不能从中推断整模 logits 的定量占比。[逐阶段原件](evidence/k-prefill-stages.pISEYX/layers.jsonl)

固定 H1 另构建了独立联合合并候选 `aa5bf0f86510d65c7be0d4b3824fbedf99bc46b5`，保留原分页 prefill 和 FP32 冷路由回传，仅在 decode 采用一次原生 finalize。镜像与旧 H 的 24,000 个时延样本分开记录，需重新验精度。[补丁](evidence/h-w8-build.3vhvjM/h-joint.patch)

启动回收对照 `rlEYKm` 使用原 48 GiB no-swap 配额、相同 36 个注册层和原 3 GiB 余量要求。仅在该容器的 cgroup 内做了 7 次回收，每次调用前后 memory.current 净下降 3.51–3.88 GiB；不能把这些瞬时差的和解释为额外可用内存。40 层全部完成注册或原生初始化，KV 仍为 517,504 tokens，开始实际 full decode 图捕获。原启动器的 120 次健康轮询在仍有编译任务时到期，试验清理器停止了服务，未获得图重放吞吐。已从同一镜像的已停止容器提取 83 MiB Triton 编译缓存，下一次冷启动保留完整 1–16 桶、相同资源门限，延长捕图等待。[内存回收记录](evidence/p-device-graph-w8-statefix.rlEYKm/reclaim.jsonl) · [捕图开始日志](evidence/p-device-graph-w8-statefix.rlEYKm/server.log)

CPU 激活动态量化补测使用五层同一批 5,120 个真实 token。对 FP32 绝对最大值乘以预计算 `1/127`，所有行的 scale 与 NPU 逐位一致；原先除以 127 有 291 行不一致。使用匹配的 scale、倒数乘法和 ties-to-even，10,485,760 个量化结果中剩余 106 个不相同，原版为 168 个。尚不满足位级复现，未替换为正式服务实现。[各层、各算术变体](evidence/k-quant-rounding.15AQjP/layers.jsonl)

## 超槽 prefill 连续复制的实测效果

真实第 10 层、1,024 个输入 token、198 个唯一专家、128 槽，逐行同步与连续异步方案每次均搬 626,503,680 bytes（597.48 MiB）。按六字段与连续物理段推算，复制提交从 1,188 次降到 294 次。每种方案预热 10 次，随后 100 次成对交替，均对照全驻留输出，两端各在首尾回读六字段和页表。同步 P50/P95 为 9,209.5/37,069.3 ms，连续异步为 84.88/139.81 ms；100 对中异步均较快。同步的前后半程中位数为 3.89/11.93 秒，异步为 84.08/85.81 ms。**108.5× 是该层整次调用中位数之比**，包含 host staging、提交、等待、两次投影及合并，未单独拆解各项耗时。后续整模采用相同槽表、同主机内存后端配对。[原始 200 次测量](evidence/registered-wave.bMoAUB/prefill.json) · [离散程度与成对统计](evidence/registered-wave.bMoAUB/audit.json)

重新核查当前镜像的 CANN 9.0.0 dynamic_quant 源码及真机算术：独立 `npu_dynamic_quant` 与模型调用的 `npu_moe_init_routing_v2(quant_mode=1)` 在 5 个整层输入上有 171/10,485,760 个 INT8 输出、291/5,120 个 scale 不逐位相同。此前以独立算子标定的 106 个差异不能代表路由器。原 CPU INT8 与真实路由器有 37 个不同；使用独立合成的 BF16 尾数组合在设备上标定后，五层实样全部路由 INT8 复现。合成表比较显示相对原始除法仅 7 个最大值尾数在正负半最大值时需要修正。独立隔离的 CPU 镜像 `89c5b65d01e6…` 默认关闭该修正，且保持 SwiGLU 再量化不变。其合成留出指数、真实 scale 以及整模精度仍须单独验证。[路由器与独立算子逐层结果](evidence/k-router-quant.MaWSB6/layers.jsonl) · [源文件哈希与运算顺序](evidence/cann-w8-source-audit/source.txt) · [候选补丁](evidence/k-w8-build.FOmoOR/routed-quant.patch)

无逐步 logits 采样的 C8 初筛基线：同机全驻留 W8 eager，1,024 输入、128 输出、40 个请求全部成功，提交 5,120 tokens，用时 90.824 秒，提交吞吐 **56.37 tok/s**；640 次调度日志均观察到 8 个实际 decode 请求。P95 TTFT 28.47 s、TPOT 209.06 ms、E2E 40.55 s。报告工具起初错误地把 Docker 的 `-lc` 字符串当作 argv 数组，原始请求无错。已改为解析实际命令并复算原件；该基线单独不足以判断候选提升。[无探针基线](evidence/same-c8.IxojgZ/recovered-base.json)

第二个独立全驻留进程跑相同无探针 C8 格得 57.44 tok/s，相差 1.89%。每轮 40/40 成功、每请求 128 个已提交 token、640 个实际 C8 decode 步。自由到达下只有 11/40 个请求的输出 ID 哈希跨基线进程完全相同。吞吐和已提交长度可比较；精度仍以固定前缀或有序批独立复核。对照候选仍未产生这一格的结果。[两轮原始统计](evidence/same-c8.IxojgZ/base-replicate.json)

全驻留同一进程随后完成 1,024→128 的 C16 初筛：80/80 请求，10,240 个已提交 token，148.63 tok/s，640 个实际 C16 decode 步。C8 是进程第一个性能格，C16 在其之后运行。两次独立 C8 的前八个请求 TTFT 中位为 14.00、13.85 秒，随后 32 个请求为 0.70、0.68 秒；C16 首批 16 个为 1.20 秒，随后 64 个为 1.09 秒。保留完整窗口作为各格成绩。由于首批延迟明显不同，不将 C16/C8 的吞吐比解释为纯并发扩展性。[C16 全格指标](evidence/screen-base.FwEkGB/1024-128-c16/summary.json) · [首批和后续请求对照](evidence/screen-base.FwEkGB/first-batch-latency.json)

对已冻结的 30 个保留 fixture、两种前态作事后选择上界核验：每种前态的 30 个 C8/C16 总条件中固定 H1 均比同步 P 更快（两种前态合计 60/60）。假定完美知道每次开销、选择器零成本，在这些独立固定入场状态上的最优选择与始终 H1 相同，相对最佳固定方案的上界为 1.00×。所以仅重新划分原 3 个分档，无法在这组输入与这两个后端上做到 1.05×；应优先改善分页后端本身，并用新的冻结输入检验包含缓存演化的整段服务策略。[逐并发与前态的上界](evidence/service-cost.GOjrWV/frozen/oracle-ceiling.json)

## 同一 C8 服务负载：全驻留与 128 槽同步分页

同一台 910B4-1、只读 W8 权重、相同 eager 命令和 KV/GDN 预算。独立启动两个服务，无 logits 探针、MTP 或图；各提交 40 个冻结的 1,024→128 请求，两端均完成 5,120 tokens，640 次 decode 调度均为真实 C8。基线和候选均在进程的第一个性能格运行。下面是一轮快速筛选，不是正式 G3。

| 实测 | 全驻留 B0 | 128 槽同步分页 P |
|---|---:|---:|
| 已提交输出 tok/s | 56.37 | 9.58（−83.0%） |
| 客户端中间 60% 窗口的非首 token/s | 65.33 | 11.30 |
| P95 TTFT / TPOT / E2E | 28.47 s / 209.06 ms / 40.55 s | 87.63 s / 532.14 ms / 137.57 s |
| 活跃窗口整卡 HBM 采样峰值（含 KV/GDN） | 52,659 MiB | 38,945 MiB |
| 进程组 RSS 求和的采样峰值（含重复共享映射） | 14.94 GiB | 44.68 GiB |

同步分页不只在首批变慢。首批之后 32 个请求的中位 TTFT 从 0.70 s 升到 47.87 s，从首 token 到末 token 的中位时间从 11.84 s 升到 52.17 s。两边各有 5,080 个相邻单 token 到达间隔，其中位数从 92.0 ms 升到 370.8 ms。这些是客户端观察，不能归因为某个算子。已有等 KV 三轮的净非 KV HBM 节省 13.395 GiB（35.54%）另行成立。自由到达下 B0/P 有 13/40 个请求输出哈希相同；独立 B0/B0 对照为 11/40，因此仍使用冻结前缀 G1 判精度。

[完整对照与容器审计](evidence/same-c8-repair.Qn75XF/base-sync.json) · [逐请求和到达时间分析](evidence/same-c8-repair.Qn75XF/base-sync-client.json) · [整卡和 RSS 采样](evidence/same-c8-repair.Qn75XF/base-sync-resources.json) · [等 KV 净 HBM 三轮](evidence/g2-series.pKdi7x/result.json)

**同格异步环形缓冲已完成。** 128 槽、40/40、5,120 个已提交 token、640 个 C8 decode 步。`acl_ring_async` 为 **16.18 tok/s**：相对同步分页 **1.69×**，相对同格全驻留 **0.287×**。P95 TTFT / TPOT / E2E 为 44.43 s / 358.68 ms / 88.85 s。其活跃窗口整卡 HBM 采样峰值 38,951 MiB，进程 RSS 求和峰值 44.35 GiB；整容器从启动计的 cgroup `memory.peak` 达到 48 GiB，采样无 swap。环形缓冲是有收益的分页实现，仍未弥补全驻留与卸载的差距。三臂都完成了相同请求，后续 32 请求中位 TTFT 为 B0 0.70 s、同步 47.87 s、环形 23.54 s。[三臂计时](evidence/same-c8-repair.Qn75XF/base-sync-ring.json) · [环形逐请求复算](evidence/same-c8-repair.Qn75XF/base-ring-client.json) · [三臂内存](evidence/same-c8-repair.Qn75XF/base-sync-ring-resources.json)

**CPU 路由量化的镜像内验证。** 在冻结镜像 `89c5b65d01e6…` 中，5 个实际 prefill 层的 10,485,760 个 INT8 值、5,120 个 scale，以及另外 5 档合成指数的 1,310,720 个 INT8 值、640 个 scale，均与本机原生路由算子逐位相同。旧 CPU 实现两组分别有 37、276 个整数差异，本次修正未改 scale。此结论只适用于已测的路由输入量化；SwiGLU、投影、最终合并和整模 logits 分别验证。[镜像内分层分指数数据](evidence/k-router-service.UsShA1/math.json)

## CPU 路由量化修正后的整模和冷专家误差

`89c5b65d01e6…` 的短答 C1/4/8/16 均通过（29/29）。同一冻结长输入中，匹配 B0 的已提交前缀从原版 8 个 token 延长到 16 个；第 17 个 token 为 B0 11699、K 561。首步输入相同，248,320 个 logits 中 229,723 个超出逐值容差，最大绝对误差 1.46875；只比较分歧前的 17 步，没有用分歧后的 logits 统计误差。**这版 K 未过整模精度，不进入吞吐验收。** [原始前缀逐步比较](evidence/k-router-service.UsShA1/prefix.json) · [批次短答](evidence/k-router-service.UsShA1/batch-summary.json)

对第 0、10、20、30、39 层的 14,523 条真实冷路由，比较相同输出位置上的 29,743,104 个专家输出元素。参照改为模型的原生路由动态量化、NPU 投影和 SwiGLU，而不是独立 `dynamic_quant`。仅修正 CPU 输入量化，非逐位一致的专家输出从 139,262 降到 9,466，相对 L2 从 1.02e−3 降到 6.88e−5；两者单层输出均无超容差元素，不能代替整模门禁。

固定整数输入、token 和权重 scale，只改变浮点乘法顺序：以 `acc × weight_scale × token_scale` 计算时，gate/up 的 14,871,552 个 BF16 元素和 down 的 29,743,104 个 BF16 元素均逐位匹配对应 NPU 投影；原先先乘 token scale 分别有 52、119 个差异。SwiGLU 单独固定原生输入，当前 SiLU 配合倒数乘法将 7,435,776 个 INT8 中的差异从 8 降为 2，scale 仍有差异。先独立实现了只换投影顺序的 CPU 候选，避免一次改变两处后无法归因：`d51e2cfce` / 镜像 `e285b06eb8a9…`，默认关闭新开关，仅实验容器启用。新镜像尚无整模验收成绩。[逐层实测与聚合](evidence/k-routed-stages.Hdjb02/summary.json) · [镜像内 CANN 源文件指纹和计算顺序](evidence/k-router-service.UsShA1/cann-swiglu-math.txt) · [独立候选补丁](evidence/k-w8-build.imdVLG/weight-first.patch)

**注册主机内存的连续 prefill 复制进入整模对照。** `c0e3fb4bc383…` 在 48 GiB no-swap 配额内启动，40 层共 6,400 槽，其中第 0–3 层全驻留，另外 36 层注册主机权重。1,024 输入的 32 个输出 token 均与 B0 相同，33 个可比步的全词表 logits 最大绝对差均为零；短答 C1/4/8/16 共 29/29，实际解码批覆盖四档。启动至退出观测的 cgroup 峰值 39.84 GiB。这是 eager 冒烟，不是 G1、G2 或吞吐验收。与原始 mapped eager 的单卡无探针 C8 对照已启动，保持相同槽表、权重、并发、输入和镜像内后端配置，仅启用新 prefill 实现的候选另行计时。[真实批次、槽和内存](evidence/bulk-service.tw9coV/eager.json) · [逐步 logits](evidence/bulk-service.tw9coV/prefix.json)

实际服务槽表的替换策略补测：冻结 6,400 槽和 prefill 后所有权，对 72 步真实 decode 回放，仅靠历史频率和 LRU 联合替换，在保留 C8/C16 各少传 0.57% / 2.51%。相同条件下，预知未来的理想替换仍需原 LRU 字节量的 55.06% / 52.08%。保留此结果作替换策略优先级依据，不将字节节省算作吞吐提升。[详细实验边界与数据](W8-PLACEMENT-RESULTS.md)

**宿主机 CPU 争用（2026-12-10，服务器 +08:00）。** 17:00 至 19:10 的 sysstat 样本跨越 B0、同步、环形和 mapped 运行区间，整机每十分钟平均空闲 1.87%–4.88%。单独核对连续复制 C8 活跃窗口，`/system.slice/cron.service` 内 PID 1869 在 12.89 秒实测平均使用 28.93/32 个逻辑核，进程启动于 12 月 2 日；这个短窗口不能用于反算以前各实验的独占性能。未修改宿主进程。已有端到端时间保留为共享现场观测，未证实外部进程是回退的唯一或主要原因。后续增加运行期间每核占用与最高 CPU 外部进程的区间采样；独占对照需由设备管理员协调。[历史整机窗口](evidence/same-c8-repair.Qn75XF/host-cpu-sar.txt) · [同窗进程增量](evidence/same-c8-repair.Qn75XF/bulk/external-cpu.json)

## 同槽同负载：mapped 原版与注册连续复制

40/40 个请求，1,024→128、C8、每臂 5,120 个已提交 token。两臂均实际执行了 5 次单请求 1,024-token prefill、5 次 4,096-token、5 次 3,072-token，均有 640 个 C8 decode 步；相同权重、非均匀 6,400 槽、48 GiB no-swap 配额、无图、无 MTP、无 logits 探针。

| 实测 | 原 mapped eager | 连续注册复制 eager |
|---|---:|---:|
| 已提交 tok/s | 14.68 | 3.58（原版的 24.39%） |
| P95 TTFT / TPOT / E2E | 94.04 s / 403.87 ms / 110.52 s | 412.57 s / 808.69 ms / 425.90 s |
| 首批后 32 请求中位 TTFT | 44.35 s | 236.09 s |
| 同 32 请求首 token 至末 token 中位耗时 | 15.96 s | 13.92 s |
| 活跃窗口整卡 HBM 峰值（含 KV/GDN） | 44,070 MiB | 44,070 MiB |

第 10 层回放的连续复制收益未转化成该服务负载上的收益。额外等待在首 token 之前很明显；TTFT 同时包含服务排队、运行时、预填充等，不能将这 192 秒全归给 ACL 复制。此结果为共享主机的一轮，未对同一负载获得独占 CPU 的等价测量。暂不将连续复制提升为默认。另构建默认关闭的 `8785ff9fd`，使超槽 prefill 复用设备读取 mapped 主机权重的六字段 gather，先验证按波输出、物理字节与页表，再决定是否跑服务。相同方向的专门 profiler 测量另列，不混入表中。

[五臂完整吞吐对照](evidence/same-c8-repair.Qn75XF/five-arms.json) · [相同负载验证和延迟](evidence/same-c8-repair.Qn75XF/mapped-bulk-ab.json) · [整卡峰值和主机 RSS](evidence/same-c8-repair.Qn75XF/mapped-bulk-resources.json) · [设备 gather 实验补丁](evidence/p-graph-build.GW3xe9/gather-wave.patch)

**同一真机层的下一次对照（`8785ff9fd`）**。第 10 层、1,024 个输入、198 个唯一专家、128 槽，使用同一份注册主机权重，同一消费者流。两臂预热各 10 次、各正式计时 100 次，逐次交换先后顺序，每次都与全驻留输出逐位相同；首尾均回读六字段物理槽和正反页表。连续 ACL 复制需要 294 次提交，设备 gather 使用 12 次 kernel launch（两波×六字段，另有行描述符更新）。单层完整调用 P50 从 102.42 ms 降至 72.00 ms，P95 从 149.80 ms 降至 72.59 ms，100 对中 98 对更快。两臂逻辑权重均为 597.48 MiB，**1.42× 只指这一层**；已将同槽整模精度和无探针 C8 纳入单卡串行队列。[真机计时原始数据](evidence/gather-wave.QIglgN/prefill.json)

## W8 图内分页在整模中的覆盖，及 CPU 激活精度

**910B4-1 / CANN 9.0.0 真机图内分页已完成冒烟。** 同一固定 mapped 镜像 `641282f6…`、相同 6,400 槽及 517,504-token KV 配置，使用此前保存的 Triton 编译缓存。完整 1–16 桶捕获耗时 20.31 秒，日志报告图内存开销 0.54 GB。分别发起 C1 至 C16 的独立批次，共 136 个短答全部与冻结的单请求参考一致；每个档位均在本批时间窗实际观察到该大小的 `npu graph: True`。共 45 个 decode 步，未见 eager fallback。32 个冻结长输入输出 token 全部匹配全驻留 graph-only；全驻留图与分页图和全驻留 eager 的共同前缀都是 24 个 token。早先验证器把 eager 结果用作所有模式的唯一参考，现并列保存同模式和跨模式结果，不把它们混作分页误差。此验证没有逐步全词表 logits 或 MTP 证据，图模式 G1 与正式 G3 仍独立。启动至退出所采 cgroup 峰值 37.85 GiB，不是净 HBM。

[图捕获和同模式结果](evidence/graph-reclaim.uAhuwu/graph.json) · [逐批请求、日志和图覆盖](evidence/graph-reclaim.uAhuwu/graph-coverage/coverage.json) · [原服务日志](evidence/graph-reclaim.uAhuwu/server.log)

**CPU 继续定位。** 只修正两次投影去量化乘法顺序的 `e285b06e…` 在 C1/4/8/16 短答 29/29，但 32-token 长输入首个不匹配为第 25 个（此前输入修正版本为第 17 个）。首步 221,647/248,320 个 logits 超差，最大绝对误差 1.109375。没有通过整模门禁。

下一项修正使用真实设备对 BF16 门控值独立标定：每个 BF16 值在 12 种合成幅度下约束其 SiLU 幅值，再以 3 种未用于求解的幅度确认；11,842 个非零 BF16 值均唯一匹配并通过留出检查（候选范围为近邻 11 个 FP32 值）。五层真实 14,523 条冷路由的门控元素全部落在表内。固定原生输入，7,435,776 个 INT8 激活、14,523 个 scale 和 29,743,104 个 down 投影 BF16 元素均逐位一致；原先的 SiLU 加倒数乘法分别有 2 / 1,339 / 2,100 个差异。用固定表构建独立镜像 `4e9dce26…`（源码 `3b528daed`），仅实验开关启用；对未覆盖的门控值、零行 scale 或非有限 scale 显式报错。仅在通过整模长输入及四档短答后才启用独立 G1，不将五层数据当作整模型证明。

[乘法修正整模 logits](evidence/k-weight-first.peG28R/prefix.json) · [合成校准](evidence/k-swiglu-lut.gUgXND/synthetic.json) · [五个真实层的比对](evidence/k-swiglu-lut.gUgXND/real.json) · [镜像补丁](evidence/k-w8-build.IfxwJL/native-swiglu.patch)


## 2026-12-10 V2 continued qualification

本轮继续执行 V2 的串行验证队列，新增证据先以候选资格和环境观测记录，不提前宣称 G1/G3 通过。

### 校准 CPU INT8 / H1 前置资格

校准版 K 镜像 `k-w8-build.IfxwJL`（源码 `3b528daedaa51ce89df3154dcc0159584c942d2b`，启用 `STRATA_K_ROUTER_INPUT=1`、`STRATA_K_WEIGHT_FIRST=1`、`STRATA_K_NATIVE_SWIGLU=1`）完成独立长输入冒烟：33 个可比步骤的全词表 logits 均在既定门限内，32 个自由生成 token 与 B0 同前缀一致；C1/C4/C8/C16 的 29 条批次响应全部通过。该结果满足进入正式 G1 的前置条件，但不等于 200 文本 + 100 图文的 G1 通过。

校准 H1 镜像 `h-w8-build.Z5mZgb` 同样完成 33 步 logits 前缀比较和 C1/C4/C8/C16 批次冒烟，当前仍只作为混合调度候选前置证据。正式 H G1 及 CPU/NPU 性能矩阵尚未完成。

证据归档：`evidence/v2-calibrated-qualification-20261210/`。

### Gather eager 冒烟

设备 gather 预填充候选完成 6,400 槽全模型 eager 冒烟：C1/C4/C8/C16 共 29 条批次响应成功且逐条精确，32 个冻结 token 的同模式 logits 前缀 32 步均通过，实际槽数 6,400，主机 W8 bank 约 27.16 GiB，cgroup 峰值约 40.1 GiB。其无探针 C8 筛选进程因端口健康轮询竞争退出，不能把该次服务筛选记作吞吐失败或通过；单独的 gather eager 正确性证据有效，Graph-gather 已重新排队。

### 共享主机标记

所有当前服务实验均附带每核采样。外部 `/system.slice/cron.service` 的 PID 1869 持续占用约 29/32 个逻辑核。因此并发阶梯和 CPU/H1 结果只能解释为共享主机观测；未获得独占 CPU 窗口前，不把其作为独占性能上界或最终 G3 证据。

### 当前队列

- 并发阶梯按 B0 → ring → candidate 串行执行，覆盖 1024/128 的 C4/C8/C16；完成后进入 Graph-only G1 和校准 K G1。
- Graph-gather 只在 NPU 空闲且 gather eager 正确性检查通过后执行，MTP 保持关闭。
- G4 容量、正式 30 格 G3、G5 稳定性和 G6 仍未通过门禁，未提前标记完成。

### C8/C16 并发阶梯初筛（2026-12-10）

三条独立 eager 服务进程按 B0 → `acl_ring_async` → 固定同步分页候选顺序完成 1,024 输入 / 128 输出阶梯。每格实际 decode 行数与请求均完成；C4 为 30 条，C8 为 40 条，C16 为 80 条。候选相对全驻留吞吐为 C4 19.47%、C8 9.82%、C16 7.25%；ring 分别为 32.54%、17.18%、13.65%。P95 TPOT (ms) 的 B0/ring/候选分别为 C4 91.95/201.52/297.62、C8 102.07/313.35/554.77、C16 104.22/516.45/981.16。

这是短输出快速阶梯，不是正式 30 格 G3；顺序执行时外部 PID 1869 持续占据约 29 个逻辑核，基线、ring 和候选的阶段性主机争用不能证明候选单独造成全部差值。数据足以说明固定 128 槽同步分页在该共享环境和该负载下没有靠并发提高吞吐，后续不把它作为提速候选晋级。保留容量价值与净 HBM 结论，继续完成独立正确性门禁与 Graph-only G1。

[三臂报告与原始单元结果](evidence/v2-c8-ladder-20261210/) · [逐时 CPU 争用采样](evidence/v2-c8-ladder-20261210/host-cpu-intervals.jsonl)

### 当前正式门禁状态

C8/C16 阶梯结束后，串行队列启动 graph-only G1，正在运行 W8 全驻留 graph 基线；其后仍按队列执行 graph 分页候选和校准 CPU INT8 G1。Graph-gather 的服务吞吐筛选、G4 容量、正式 30 格 G3、G5 稳定性与 G6 对照仍未完成。

## 2026-12-11：W8 同模式 G1、C8 吞吐及 C4 失败归因

冻结 W8 eager K、Graph mapped、Graph gather 各对同模式全驻留 B0 完成 200 文本 + 100 图文，每条 32 步，均为 Top1 9600/9600、最大绝对误差 0、非有限值和超差值 0。原始图文协议成功数均为 0/100，满足“不下降”但不能据此宣称可用；剥除代码围栏后各为 100/100，仅作诊断。Gather G1 实测 300 次 eager prefill 和 9300 次 decode replay；另测 1–16 请求档位 136/136 短答，无 eager fallback。MTP 未启用。

同一 1024→128、C8、每臂 40 请求、639 次图重放的单轮服务筛查：全驻留 180.24、原 mapped 22.13、gather 69.24 已提交 tok/s。Gather 相对原 mapped 为 3.13×，相对全驻留为 38.42%（低 61.58%）。自由到达输出哈希分别匹配 40/18/13 条；用上述独立 G1 判断同前缀精度。128 槽同步 eager 的 G2 减少 13.395 GiB 不能转记到 6400 槽 gather graph；也不能用容器内存代替 HBM。

校准 K 在 C4 服务筛查中 0/30 完成，未进入 C8/C16。服务端 watchdog 300 秒触发、随后 SIGQUIT，清理期间仍记录了 prefill 和 8 步 C4 decode。该窗口有严重宿主 CPU 争用，缺少算子级时序，尚不能认定为死锁、CPU 算术错误或网络超时；没有可报告的 K 吞吐。H 的旧未校准 `c03baea8` 首次在第 9 token 分歧，与通过冒烟的校准 `76ead107` 属不同镜像。校准 H 独立 G1 使用相同 eager 参照，继续保留 300 秒 watchdog 与 48 GiB 配额。

[校准 K G1](evidence/v2-dec11-qualification/k-cal-g1.E8Y6iw/paired-verification.json) · [mapped G1](evidence/v2-dec11-qualification/graph-g1.o5lkKx/paired-verification.json) · [gather 冻结身份与 G1](evidence/v2-dec11-qualification/gather-freeze.json) · [C8 三臂延迟、吞吐与内存](evidence/v2-dec11-qualification/gather-graph.SVViTe/summary.json) · [CPU C4 服务失败](evidence/v2-dec11-qualification/concurrency-ladder-cpu-cal.gMfczi/cells.log)。

CPU K 的一个具体排查结果：对五个冻结 1024-token prefill 层，按已部署的 64 MiB 共享 packed cache 和实际冷专家顺序重放，32 行切块要构造 3,997 份专家 pack（含重复构造）；128 行为 2,039，256 行为 1,204。相应构造分配量为 7.88、4.02、2.37 GiB，不是实测传输流量；同时每块 FP32 路由输出从 2 MiB 增至 8/16 MiB。保留原始算术和 32 行默认值，新增独立候选 `89f3e6b93`、镜像 `b929f25e7a32`，通过 `STRATA_K_ROUTE_CHUNK` 可测试 32/64/128/256。先在五层按原生 B0 逐位检查，再决定是否晋级整模。该试验尚无服务加速结论。

[换块后的逐层 cache 计数](evidence/v2-dec11-qualification/prefill-pack-churn.json) · [K 补丁及构建证据](evidence/v2-dec11-qualification/k-chunk-build.rWPCWN/) · [按镜像分开的资源生命周期测试](evidence/v2-dec11-qualification/contract-scope.nv4tUI/)。

冻结源码已从三份服务端仓库分别导出增量 Git bundle，传回 Windows 后重算 SHA256 全部匹配。恢复时在具有父提交 `8993f790be4cb25a955d90c9cde6882d2dcddb99` 的 SGLang 仓库中执行 `git bundle verify <bundle>` 后按清单中的 refs 导入独立分支。分页用 `sglang.bundle` 的 paging ref；校准 CPU 和 H 分别用 `sglang-cpu.bundle` 及 `sglang-hybrid.bundle` 中的同名主线 ref，分页仓库的旧 CPU/H ref 不代表校准版。

新增实验镜像 `81294e746b13` 对低多样性 prefill（路由条数超槽、唯一专家数未超槽）支持一次写入映射描述符后按字段 gather，保留原生 GMM、原槽顺序和图捕获地址。此开关默认关闭。冻结保留集 C8/C16 在最后一次 prefill 中，36 个分页层分别使用 210–242 和 219–246 个唯一专家，均超出各层槽数，故这个分支无法解释这两条保留 trace 的回退。独立 CPU 和分页新镜像均须各自通过准确性及计时验证。

[源码包与分支列表](evidence/v2-dec11-qualification/dec11-sources.636426/) · [分页补丁和构建](evidence/v2-dec11-qualification/p-small-gather.uv2OP8/) · [按实际槽表比对的路由覆盖](evidence/v2-dec11-qualification/low-diversity-routes.json)。

跨层预取补齐到独立保留集。用 tune 输入拟合相邻层同 token 的专家关联，只给预测器当前层信息；两档并发各回放 72 个 decode 步。128 槽时，每层预取一个候选让 C8 的按需流量减少 1.2%，但计入预取后的总流量增加 21.5%；在 C16，按需和总流量分别增加 1.5% 和 15.4%。每层预取两个专家时，C8/C16 总流量分别增加 43.9% 和 30.2%。160 槽两档也均增加总流量。此策略保留为有流量代价的实验选项；隐藏这些传输所需的真实重叠仍应按时间线验证。

[冻结路由重放及命中、驱逐、实际计算的逻辑字节](evidence/v2-dec11-qualification/heldout-crosslayer.json) · [三种模式的吞吐、内存和未测项](V2-SERVICE-RESULTS.md)。

找回原 `profile-wave-mapped-eager.H5xWoo` 的实机 profiler 文件：该次运行在宿主侧因 trace 子目录为 root 所有而无法读取，设备已生成完整 trace。已按只读方式压缩导出并校验原文件。1K→8 的旧 mapped eager 记录跨度 25.79 秒；CANN 层 43,365 次同步 `aclrtMemcpy` 占用主机 API 区间并集 7.122 秒，另有 106 次异步 memcpy。它直接证明该路径付出大量同步 API 调用；其中包括 API 内等待，不能归为 7.122 秒物理链路搬运，也不能外推为新 gather 的提升量。单次 profiler 的请求输出并未由旧失败脚本落盘，故只保留运行时归因。较新 gather 的 C8 快筛在服务窗口内有 16 次完整资源采样，包含 KV 的整卡峰值 44,247 MiB，进程 RSS 求和峰值 41.83 GiB。

[原始 profiler 和区间复算](evidence/v2-dec11-qualification/recover-mapped-trace.cIGXW3/) · [同窗资源](evidence/v2-dec11-qualification/graph-gather-c8-resources.json)。

使用 72 步独立保留路由重算 Strata 风格的热度再平衡。128 槽时，按已完成 prompt 一次性重排 1,129 / 1,127 个专家槽，C8/C16 的冷 CPU 路由数从 62,491 / 132,510 降到 50,266 / 107,763，逻辑换入量分别为 3.33 / 3.32 GiB。在这个基础上每 32 个 decode 步再换 8 个槽，两个工作负载各增加 48.28 MiB 搬运，仅再减少 50 / 99 条冷路由。160 槽时这 48.28 MiB 分别减少 28 / 201 条。上述是模拟的路由和字节数；是否值得切换须用同一服务的 CPU 冷计算与换入暴露时间判断。[原始逐次换槽和汇总](evidence/v2-dec11-qualification/rebalance-heldout.json)。

校准 H1 的独立 G1 使用 eager B0 的冻结参考。为在精度通过后测出真实异构收益，另构建 H0/H2 镜像 `2143060049f8`，H0 在同一原生加权合并下串行执行热、冷计算，H2 只回传冷路由位置和原始 FP32 输出，再按 token 和 Top-K 排名复原，最后只做一次原生合并。当前为独立可复现补丁，六条固定 C8/C16 调参路由的逐位一致性和性能仍须上板验证。

[构建源码、Dockerfile 与补丁](evidence/v2-dec11-qualification/h-compact-build.2nTjIC/) · [校准 K 图文原文逐条核对](evidence/v2-dec11-qualification/k-cal-g1.E8Y6iw/free-output-audit.json)。

**校准 H1 eager 正式 G1 已通过。** 镜像 `76ead107a660`、40 层、128 槽、CPU 冷路由、原生联合合并，对同模式 B0 完成 200 文本和 100 图文，各 32 步。9,600/9,600 原始 Top1 一致，最大绝对误差 0，无非有限值或超差值。100 条图文另做自由生成，原文逐条相同；严格协议均为 0/100，剥除代码围栏后诊断均为 100/100。镜像资格与 `2143060049f8` 新 H0/H2 实验区分；纯 K 的 0/30 watchdog 结果也不计入 H1。[成对验证](evidence/v2-dec11-qualification/h-cal-formal.BW9Auo/paired-verification.json) · [逐条原文与原始 logits 审计](evidence/v2-dec11-qualification/h-cal-formal.BW9Auo/free-output-audit.json) · [运行身份](evidence/v2-dec11-qualification/g1-candidate.uOh01n/container.json)。

**6400 槽 Graph gather 正式通过 G2**（4K prefill 分块、517504-token KV、16 个 GDN 请求槽、MTP 关闭）。AB/BA/AB 六个独立服务进程三轮净非 KV/GDN HBM 分别节省 8.4121、8.4092、8.4092 GiB，降幅 22.202%、22.196%、22.196%，均越过双门槛。每个进程均生成相同的 512 tokens 和 66 条前向记录；已在 Windows 从压缩归档验证 94 个文件哈希并独立重算报告，三轮结果逐项一致。16K 分块的后续 C16 对照若晋级，将重新做同配置 G2。G3 吞吐门禁仍未通过。[三轮资源结果](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/result.json) · [原始文件、指纹及核验脚本](evidence/v2-dec11-qualification/graph-g2-series.F6Nte4/graph-g2-audit.tgz)。

**校准 K 与已通过 G1 的设备分页在同一进程、同一 128 槽布局下完成对照。** 60 条冻结 C8/C16 调参及保留路由，每条、每臂 10 次预热、100 次交错计时，恢复相同初始热集合的工作在计时窗外。1–25 个唯一冷专家、2–99 条冷路由；首末两次的输出对固定原生参照最大绝对差为 0。CPU 冷组 + NPU 热组在 60 条上均慢于 mapped eager，也均慢于 mapped graph。保留集 C8/C16，相对同为 eager 的中位速度比分别为 0.496/0.480，相对 graph 分别为 0.456/0.455。已计入实际 CPU/NPU 热冷并行与同步，在已测范围没有观察到 CPU 获胜的交点。保留分页作为这组输入上的固定选择；未测输入不外推。[完整计时和审计](evidence/v2-dec11-qualification/calibrated-cost-pair.4Wif2U/crossover.json) · [分界图](evidence/v2-dec11-qualification/calibrated-cost-pair.4Wif2U/crossover.png)。
