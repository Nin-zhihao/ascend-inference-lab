# Design

## Context

Strata 的 Qwen3.6 路径在小批将热、冷贡献分别交给 GPU 和 CPU，长 prompt 用两个 staging 缓冲按层流式供给 GPU。源码的 `hybrid_t=32` 是参考机器的行数分界。RTX 3060 上同模型家族四并发、关闭 MTP 的整机结果为 99.3 对 63.0 tok/s，比较对象是调过卸载层数的 llama.cpp。它提示应同时测 CPU 分工与分页，不能据此设定 910B 的切换阈值。[固定版源码](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/qwen35/q36_engine.cu) · [官方实验](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/docs/QWEN36.md)

新机为单卡 910B4-1、i9-14900KF、62 GiB 主存。CPU 有 AVX2、AVX-VNNI，无已暴露的 AMX/AVX-512。已有 output-v3 为 H2048、Top-8、40 层，每专家处理后 1,609,728 字节；35B 原版能全驻留。旧候选 C8 逐行 D2D 的吞吐比为 0.812，应用场景应区分 prefill、mixed 和 decode。[权重审计](../../../experiments/ascend910b/round2/W4A8-V3.md) · [真机证据](../../../experiments/ascend910b/round2/MIGRATION-ATTRIBUTION.md)

## Goals / Non-Goals

本轮交付 35B 三方对照、可复现的路线选择和 Flash 资源进入条件。以普通 W4A8 为 NPU 主路径；可用 BF16 ND/W8A8 单层检验上游代码。整机下载百 B 权重、生产发布与 950 MXFP 适配属后继工作。

## Decisions

**910B 全驻留基线修正（2026-12-08）。** 在本次固定的 SGLang 镜像中，GDN 的 prefill 按 `[HV,V,K]` 写入状态，增量 decode 却按 `[HV,K,V]` 寻址。K、V 维度相等时，两种布局的形状相同。补丁保留状态池布局，只改 decode kernel 的读取与写回地址。910B4-1 上，相对同镜像 chunk GDN 的单层输出误差（相对 L2）从 1.366 降至 0.00391。W4、W8 各自的单请求 eager 对照均恢复了正确的第二个 token。

后续在此镜像上比较全驻留 B0 与分页或 CPU 冷专家候选时，各臂使用同一 `statefix` 补丁并记录哈希，以便单独核算卸载收益。`stock` 模式用于复现故障。[补丁](../../../experiments/ascend910b/hybrid/ascend-gdn-state-layout.patch) · [910B 实验报告](../../../experiments/ascend910b/hybrid/ARCH22-RESULTS.md)

**上游取舍。** 2026-12-07 核对 PR head。以 [#51878](https://github.com/sgl-project/sglang/pull/51878) `630aaa54` 的 Ascend runner/合并契约为参照；[#55346](https://github.com/sgl-project/sglang/pull/55346) `6291cd0a` 给出 910B3 BF16 ND 图内映射和补载；[#55217](https://github.com/sgl-project/sglang/pull/55217) `787eac48` 提供 A3 W8A8 NZ 行布局与 mapped-host gather。两条图分支存在重叠，选择兼容的基础提交后按功能引入。KT 参照 [#50675](https://github.com/sgl-project/sglang/pull/50675) `1a369eb5` 的 NPU 回调及 CPU/NPU 合并；其上游端口主要是 mock 验证，已报道的 fork 测试不覆盖本机 x86、35B W4。正式启动前冻结实际集成差异、依赖 ABI、镜像 digest 和 CPU ISA。旧 vLLM 镜像仅作外部对照。

**实验臂与交叉点。** B0 为 SGLang 原生全驻留 output-v3。P 为按逻辑专家去重、缺行进 NPU 槽、沿用原生 W4 GMM。K 为 NPU 计算驻留专家，CPU 对冷路由计算并尽可能在主机侧先合并，再按原 token 行序加回。固定 112 槽为首轮比较点，控制热集、初始槽所有者、路由及 CPU 线程亲和性；K 的静态热集和 P 的动态替换另作消融。仅在两臂各有优势时加测按阶段选择。测试轴为实际 token 行数、唯一冷专家数和每个冷专家服务的行数。记录 CPU 完成、NPU 热组完成、传输、最后合并的时间戳，以整层和请求墙钟确认重叠。预取作为后续独立变量。训练/筛选 trace 和正式样本分离，正式轮次前冻结选择规则。

**KT 数值契约。** 先比一层的门控、up/down 行序、INT4 nibble 顺序、per-channel scale/offset、scale-bias、激活动态 INT8 和合并精度。KT 的 AVX2 RAWINT4/GPTQ 内核存在，但布局、分组和激活算术与 ModelSlim 需要逐项核对。只重排字节且语义等价的路径可以和 B0 做正式配对。异量化首轮仅转换同源单层，留存原始 revision、配方和哈希；用“CPU 格式参考 vs output-v3 参考”测量化差异，“KT vs CPU 格式参考”测实现误差。要升级为正式候选，必须同源、通过冻结精度门槛，并有同权重/同算术参照来分离执行位置收益；否则只报异量化结果。[KT AVX2](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/AVX2-Tutorial.md)

**正确性和性能。** 首先固定输入、position、路由、batch 行序和提交前缀测 eager；再独立冻结图与 MTP。112 槽、Top-8 的保守图上限是 14 个路由行。MTP2 的 C4 verify 目标覆盖 3/6/9/12；C8 最大 24、C16 最大 48，可能重复命中同一专家，也可能越界。覆盖表是待探测的形状；为每档 n=1..N 核对实际 verify/draft、exact/padded/eager，记录拒绝回滚后 KV/GDN，禁止以配置表代替实测。

| 判定 | 35B 正式口径 |
|---|---|
| G0/G1 | 六字段物理搬运正确，逐项路由/贡献可回译；单层同形状优先逐元素一致，变化形状 BF16/FP16 的 rtol、atol 分别为 1e-2/1e-3。冻结 ≥200 文本×32 步 teacher forcing，全部有效 logits 的 rtol=atol=1e-2，top1 ≥99.9%，无非有限值；另测 ≥100 图文，协议率下降 ≤1 个百分点。 |
| G2 | 同一候选、同实际 KV/状态预算，三轮核对净非 KV 运行峰值，相对 B0 同时减少 ≥20% 且 ≥8 GiB。另计完整 host store、锁页、KT 副本和峰值 RSS。 |
| G3 | 等整卡 HBM，同模式 B0。混合领域主判，C8/C16 × 8K/16K 输入、1K 输出。四主格至少两格含 C8，已提交吞吐 ≥1.10×、P95 TTFT/TPOT/E2E 各 ≤1.05×；其余格吞吐 ≥0.90×、三项尾延迟各 ≤1.10×。继承 30 格、主格每轮 max(200,20C)、至少三轮 AB/BA。 |
| G4/G5/G6 | G4 容量单列。G5 C8/C16 混合至少 60 分钟且 ≥1,000 请求，校验全部成功，无 OOM、挂起、卡错或泄漏。G6 复测同硬件调好图与 MTP 的 vLLM-Ascend 原版，区分同模式与最佳对最佳。联合档未过只能报覆盖到的诊断结果。 |

冻结协议和稳定性细则引用[既有口径 A](../optimize-strata-expert-streaming-ascend910b/design.md)。同一候选需通过 G0/G1/G2/G3/G5/G6 才能声称 35B 综合通过。外部基线仅用于检验跨引擎收益；P、K 相对 B0 的变化才用于解释卸载机制。

## Risks / Trade-offs

CPU 负载会与调度线程和 DMA 争用主存带宽。比较全命中、全冷、部分命中，以及每个冷专家单行/多行；记录 P/E 核分配、峰值 RSS、锁页上限和 swap 增量。上游 A3 的 MemFabric 和 mapped-host 支持需在本机验证。发生 ABI、精度或资源阻塞时记下最小复现，另一条独立路线继续。对照热启动和冷启动分别报告，系统 profiler 数据与正式吞吐分开。

## Migration Plan

独立目录和临时服务窗口，先核对卡占用，运行后恢复占用前状态。冻结权重、启动参数、trace 和结果哈希。先原生 B0，再单层 P/K，再择优整模，失败分支保留数据。Flash 入场前锁定具体模型、卡数与内存拓扑，计算 HBM（常驻权重、槽、暂存、KV/GDN、图/MTP）及主存（完整专家源、CPU 重排、副本、锁页、OS 余量）的启动与运行峰值。KT 教程所列约 137 GiB 仅为一个 Flash CPU 专家包，已超过本机物理主存；需按实际 checkpoint 重新预算。资源不足时交付缺口，换机或选型待该里程碑确认。[KT Ascend 部署说明](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepSeek-V4-Flash_tutorial_for_Ascend_NPU.md)

## 迁移差距与上游能力边界（2026-12-09）

本节记录对照 SGLang Paged Experts PR #55346 / #55217、Ascend runner 契约 #51878、KT 回调方向 #50675，以及 本地对照的 Strata Qwen3.6 CUDA 实现后的迁移差距。上游代码和社区性能数值仅作为候选设计依据；910B4-1（DAV_2201 / arch22）与本机 `output-v3` 上的结果才可作为支持与验收证据。#55346 的 BF16 ND 图分页结果、#55217 的 A3 W8A8 NZ / mapped-host 结果均不等于 arch22 W4A8 支持或端到端收益。

### 能力盘点

| 能力 | 当前状态 | 尚缺的适配或证据 | 优先级 |
|---|---|---|---|
| 路由回读、去重和槽位重映射 | **原型已验证**：W4 六字段、112 槽、重复路由、边界分波、跨层失效、失败重试和单层加权输出；当前 P 在主机整理路由，使用同步 `aclrtMemcpy` 后调用原生 W4 GMM | 设备侧逻辑专家→物理槽映射、当步 miss 压缩、槽位决策、完成事件与消费事件；验证原生 dispatch `npu_moe_init_routing_v2` 的 `active_expert_range` 在该路径能否跳过波外路由，检查分波累加精度 | P0 |
| W4 图内按需换入 | **未验证**：B0 eager statefix 有 C4/C8/C16 正确性记录；B0 图和 MTP 关闭，P 尚无整模图内换入 | 从 BF16 ND / W8A8 NZ 的上游实现适配 `output-v3` 六字段；图捕获期间固定地址、设备侧路由/槽表更新、图重放的拷贝顺序、超槽分支、部分失败和 fallback。先单测 graph-only，不能由配置或捕获桶列表推断已执行图 | P0 |
| 主机专家存储与 mapped gather | **未验证**：P 当前源行来自 CPU tensor 并同步复制；实测映射能力、分配器、锁页状态和 gather 消费路径均未冻结 | 对比 pageable、预注册/锁页、设备可见 mapped host。验证本机 CANN/驱动/allocator API、源指针注册生命周期、NZ 物理行描述符、六字段偏移和映射读一致性；同一冻结 miss 路由下记录 H2D bytes、提交时间、设备读时间、等待和 RSS。mapped gather、MemFabric 与常规异步 DMA 分别测试 | P0 |
| 稀疏拷贝与布局契约 | **未迁移到 W4 服务路径**：现有探针按字段/行 memcpy；上游经历过 group-pack 和 sparse-copy 两种策略 | 布局元数据需随 buffer 一起传递，涵盖格式、行宽、padding、scale/bias 字段与 generation。补测预拷贝、图捕获、layout 缺失时拒绝或 fallback；上游 A2 评审已有跨层预拷贝丢失布局描述后 gather 超时的记录。不能把“地址可映射”当成“布局可正确 gather” | P0 |
| MTP2 + 分页图 | **未验证**：`verify4/8/16` 是形状回放，不是实际 target/draft；分页与 MTP2 没有通过整模测试 | 按实际捕获/replay 记录 draft 与 verify 行数、接受 token、拒绝回滚后的 KV/GDN、槽位提交策略和 eager fallback。112 槽/Top-8 的 14 行界限是保守设计界限，须测 14/15 行及重复/唯一专家分布。C4 MTP2 目标桶 `[3,6,9,12]`；C8/C16 分别审计目标桶 `3,6,…,24` / `3,6,…,48` 的实际 replay、padding 或回退 | P1（先于正式吞吐） |
| 跨层预取、热度和换槽策略 | **策略分析存在，运行时未接入**：历史 trace 显示 LRU、LFU-decay、fixed-hot 和 Belady 的总流量接近；旧预取样本 1,056 次仅 94 次有用 | 在相同 W4 连续 decode trace 上先评估 SGLang 当前层到下一层预拷贝和 Strata 的热度/提交后更新；记录有用/浪费字节、被淘汰热槽、关键路径覆盖率和一致性。draft 被拒绝时不能把未提交路由写入长期热度。只有按需 paging 验证后仍有暴露等待，才启用预测 | P2 |
| Strata 长 prefill 双缓冲 | **未迁移**：当前 P 是单层按需分波；没有跨层 staging ring 或 `copy-ready / consumed` 双事件流水 | 以固定 HBM 比较单缓冲、双缓冲、下一层预取；核算额外显存、H2D/D2D 竞争、误取字节和长 prefill/mixed P95。Strata 在低驻留比例下还会选择整层搬运或合并连续驻留段，阈值必须按 arch22 W4 实测决定，不能移植 `hybrid_t=32` 或 CUDA 的驻留比例阈值 | P2 |
| KT CPU 冷专家 | **异量化原型**：AVX2 BF16 回调和 NPU/CPU 合并已测；K 的冷专家使用同源 BF16 算术，不是 W4A8 等价路径 | 先建立 output-v3 W4A8 六字段到独立 CPU 格式参考的转换与 golden；核对 nibble、per-channel scale、scale bias、动态 INT8 激活及输出合并，再分解量化误差/CPU 实现误差。之后单独测绑核、线程配额及 CPU/NPU 重叠。KT RAWINT4/GPTQ_INT4 不可仅凭名称认定与 ModelSlim 兼容 | P2 |
| 图状态与 GDN statefix | **eager 正确性已验证，图状态未验证** | 同一 statefix 哈希下分别验证 B0 graph-only、MTP-only、联合图的捕获覆盖、state layout、拒绝回滚及 KV/GDN 恢复；分页候选须复用通过的状态契约 | P0 |

### 已知性能和容量约束

- `decode8` 层回放的 35 个唯一 miss 对应 53.73 MiB。若把本次 B0 回放的全部 1.01 ms 墙钟都用于搬运，需要约 55.8 GB/s 的有效带宽，计算、路由和同步尚未计入；这不是带宽实测值。后续应使用同方向、相同物理布局的实测带宽和设备 timeline 解释。
- `COPY-ATTRIBUTION.md` 测得原始 210 次同步提交 9.281 ms、连续段 42 次提交 6.059 ms（已打包源）；现场打包再传输为 17.642 ms。因此当前证据支持减少暴露 miss 字节/隐藏 DMA 或减少提交，未支持在关键路径现场打包。
- 以 40 层、每专家 1,609,728 B 估算，112 槽相对 256 全驻留的权重毛节省约 8.64 GiB；192 槽约 3.84 GiB。两个完整专家层暂存约 0.77 GiB。需按实际 HBM allocation 核验，不能将毛节省当成 G2 净收益；若两个完整层缓冲均为新增且其他分配不变，112 槽的理论净差为 7.87 GiB，低于 G2 的 8 GiB 门槛。
- #55346 的 11.75 → 54.53 tok/s 是 910B3、BF16 ND、C4 分页 eager/full graph 的对照，主机内存方案也变了。#55217 的 203.23 和 206.82 tok/s 是 A3、W8A8 NZ、C4 下 mapped gather 和 MemFabric 的对照，均关闭 MTP 和跨层预拷贝。这些结果用于筛选机制；本机 W4 的各项收益独立测量。

### 后续验证顺序

1. 固定 statefix、W4 checkpoint、112 槽和真实路由。先用全命中比较 B0、现有 P 和设备侧重映射，隔离路由回读与同步；再验证六字段、超槽分波和逐路由合并。
2. 单独对比同步 memcpy、预制锁页异步 H2D、mapped-host gather；通过六字段回读、layout 描述、并发读写和故障回退门禁后，再接入原生 W4 GMM。
3. 对正确的 eager P 路径测试 graph-only，核验实际 capture/replay 及 14/15 行边界；然后单独测 MTP-only，最后测试分页 + graph + MTP2。B0 也独立完成这些模式验证。每级保存实际行数、回退原因、接受 token、已提交吞吐、KV/GDN 状态及 HBM，按任务 3.1–3.3 决定是否冻结新候选。
4. 仅当设备侧按需换入相对 B0 显示可隐藏/减少的成本后，再测跨层预取、热度策略、双缓冲及 CPU W4 冷专家。单层诊断通过后，仍须按现有任务完成整模正确性和正式收益验收；原 2.4 仍记录为当前 P/K 无净收益。

上游实现定位：[#55346 BF16 ND 图分页](https://github.com/sgl-project/sglang/pull/55346) · [#55217 W8A8 NZ / mapped gather](https://github.com/sgl-project/sglang/pull/55217) · [#51878 Ascend runner 契约](https://github.com/sgl-project/sglang/pull/51878) · [#50675 KT 回调方向](https://github.com/sgl-project/sglang/pull/50675)。本机证据：[实验矩阵](../../../experiments/ascend910b/hybrid/layer-matrix/RESULTS.md) · [拷贝归因](../../../experiments/ascend910b/hybrid/layer-matrix/COPY-ATTRIBUTION.md) · [B0 并发审计](../../../experiments/ascend910b/hybrid/b0-eager-batch-w4/audit.json) · [历史路由策略回放](../../../experiments/ascend910b/round2/ROUTE-REPLAY.md) · [CUDA/910B 调研](../../../experiments/ascend910b/round2/STRATA-CUDA-910B-PERFORMANCE-INVESTIGATION.md)。
