# Strata CUDA 与 910B W4A8 性能差异调查

2026-12-04。Strata 官仓 `main` 与 `v0.2.25` 指向 `781d7d55abe30e99eb9394a8601f68536cf99f6c`。910B 侧锁定 910B4-1（arch22）、CANN 9.2.1、驱动 26.0.rc1、vLLM-Ascend 0.30.0 镜像 `20c355f50b3b…`，镜像源码 `c09d3e20b9c45c80b34ae3781440d90904a44023`。模型为 Qwen3.6-35B-A3B 的 `output-v3`，普通 ModelSlim packed INT4/INT8 W4A8。另查了同期 A5/arch35 的上游合并记录。

当前直接证据指向专家权重搬运及 MoE 调度。910B 原生 W4A8 已可计算该模型。候选把每层路由拉回主机、同步搬权重并同步等待计算完成；prefill 和 mixed 还会绕过常驻槽进入共享回退池。Strata 的 GPU 路径用自己的路由、计算与拷贝编排削掉或隐藏这些工作。公开收益同时受量化、KV、MTP、基线是否全驻留和负载形态影响。

## 公开实验如何比较

| 原始记录 | 实验结果 | 与 910B 验收的关系 |
|---|---|---|
| Strata 白皮书 §4、§6，RTX 5070 12 GB + Ryzen 7600。Flash-Next，Q2_0/IQ2_XS/IQ3_XXS，长 prompt 单请求，最多 4 个 MTP draft，256 个生成 token，自动槽和长上下文量化 KV | Q2_0 4K 539 prompt tok/s、94.6 输出 tok/s。IQ2_XS 4K 将部分冷专家读取从 GPU copy kernel 改为独立 DMA 后从 70 到 78，IQ3_XXS 从 56 到 65。后台补槽消除下一轮等待的 Q2_0 消融为 91.7→94.4。报告将 262K 场景的退化与槽数及 MTP 接受率下降联系起来。 | 可直接借鉴的是每次只改一项的 DMA 和生命周期消融。白皮书主表不是同权重的全驻留 A/B，也不是 C8/C16 mixed 服务基线。其 CPU-side 冷专家只搬 activation，910B 当前没有这一分支。 |
| Strata 社区 Volta 实测，V100 32 GB，同 IQ4_XS 权重和设置，开关 `STRATA_SM70_TABLE` | 两个倒序对照中 decode +9.8% 和 +15.0%，prompt 速度不变，生成 token 逐个相同。 | 证实特定架构 decode kernel 确实能带来收益；它属于计算核消融。 |
| Strata #1524，单张 RTX 5090，Swift 1.5 IQ2_XS，同驻留槽、INT8 KV，四路对照 | 四路 decode 为 1.31×（写作）与 2.07×（工具编程），含 prompt 等阶段的整段吞吐为 1.27× 与 1.71×。 | 更宽的 MTP 验证、合并专家执行、CPU 专家与调度同时变化。维护者要求逐项拆分，该 PR 已关闭未合并。它回答了为什么有大幅 C4 提升，也说明提速不能全部计入缓存。 |
| Strata #2275，双 GPU layer split，96K/192K 负载 | 96K 单流 1,555 prompt tok/s、约 135 decode tok/s，记录了 147/179 draft 接受。另一路 prompt 读入期间，已在 decode 的槽约 3.67 tok/s，双方同时 Decode 时该槽约 36.6。四路 TTFT 为 51.1/102.9/154.6/206.4 秒。 | CUDA 也有长 prefill 压制 decode 的实测，单请求输出速率不能预测 mixed 批 P95。该 issue 是特定版本与机器的记录。 |
| llama.cpp 已合并 #29887，RTX 4090/5090，Qwen3.8 Flash-Next Q4_0 93.7 GiB，MTP 关 | 默认 `--fit` 的 4090 25.0→39.4 tok/s，5090 30.8→54.5，改为 `-cmoe` 加大缓存则达到 67.8。只在 ≤32 token 的批使用专家 LRU 并上传 miss，大批回到旧路径。 | 最接近缓存消融的正例。全模型无法驻留单卡，基线按层 offload。5090 的 2.20× 还改变了专家放置，1.77× 沿用 `--fit` 并计入缓存。 |
| llama.cpp #24524 / #20757，社区 adaptive MoE cache | 作者在 4×3090 的 `tg300` 下对比 CPU-resident 基线，把命中行交给一个 GPU 批量 matvec，冷行继续在 CPU 算。PR 汇总了先前同步逐层搬权重约 3× decode 回退、Metal 分支 97–99% 命中仍约 2× 慢的报告。 | 与本项目的同步问题相似。CPU baseline、GPU 全驻留 baseline 是两个问题。该 PR 已关闭未合并，测量是社区报告。 |
| 同类论文 Fiddler、MoE-Infinity、Ostinato | Fiddler 将部分冷专家交给 CPU，按场景相对不同基线报告 1.26× 单批、1.30× 长预填充。MoE-Infinity 着重受限显存和 batch 1 的稀疏追踪。Ostinato 让驻留专家原位参与 forward，短 prompt/单步由 CPU 算冷专家，长 prefill 去重 H2D，结果随基线配置改变。 | 共同指标是有多少跨总线字节、等待和调度成本暴露在关键路径。CPU 冷路需要量化算术与布局、并发 CPU 容量和精度验证，属于独立方案。 |
| 华为 MoE-CORE，950PR，表 1 的精确模式 | DeepSeek-V4-Flash 相对 LoD 的 decode 提速 1.39–1.75×，前四组 TTFT 上升 1.4–4.1%，LongBench v2 TTFT 降低。GLM 也有 decode 改善。 | 昇腾上也有正例。它对比超显存分层卸载，C1，DeepSeek 不开 MTP；量化和硬件与本项目不同。 |
| vLLM-Ascend #18604、#22737 | #18604 在 2026-11-18 合并，显式 A5 guard。公开 DeepSeek/GLM 卸载样例 18.70/7.87 输出 tok/s，分别是两套顺序请求实验，各为 C1 口径。#22737 于 2026-11-30 合并，加入双层池的下一层提前搬运和跨流事件。PR 公布 CPU UT，配对 NPU 性能栏待测。 | 证明厂商已有超显存容量和图执行方案。MXFP4/8、量化适配、图和模型验证都在 A5。A5 PR 未提供本项目 910B 等 HBM 吞吐改善的证据。 |

本次未检索到同时满足 910B/arch22、普通 W4A8、Qwen3.6-35B-A3B、同 checkpoint 全驻留与卸载、等 HBM、C8/C16 混合负载的公开成对结果。已检索范围包括 Strata 官方发布、文档和源码、该仓 issue 和社区附件、llama.cpp PR/issue、CANN 产品兼容表、vLLM-Ascend PR 和硬件 CI 范围，以及 CPU/设备异构 MoE 论文与 Ascend 分层稀疏专家论文。

## 逐段对照

| 环节 | CUDA Strata | 910B 实物与归因 |
|---|---|---|
| GPU 计算 | `native_moe.cu`、`moe_mmq` 等按 pack 与 GPU 架构调度。热点可直接参与矩阵计算。`STRATA_MMQ_DIRECT` 是有格式与层条件的可选指针表路径，普通路径也可能 gather。不能假定所有报告开启了该开关。 | W4 原生 dispatch、GMM1、SwiGLU、动态量化、GMM2 和 combine 已用真实分片验证。当前 GMM 用的是设备 tensor 中排列好的物理专家组。没有验证可在一次现有 W4 GMM 中跨两个池，按每个 expert 的任意指针读取。计算本身和两池取址能力需区分。 |
| 路由 | `expert_source.cpp` 有部分驻留计划与 `device_hits_only` 特定分支，可在设备上安排命中行。decode 策略既可走 CPU miss，也可启动异步搬运。 | `binding.py:128` 逐层做 `.cpu().reshape(-1).tolist()`，CPU 规划后在 NPU 创建物理 ID。`storage.py:85` 每个 slot miss 前同步，再做六字段拷贝。MoE 结束又有 stream fence。全命中仍有路由回读和计算栅栏。 |
| Prefill/mixed | 可对冷专家去重、用准备好的锁页源和多流事件流水，部分路径可原位读驻留槽。 | 任一 prefill 即用共享整层逻辑回退池，即使同层 slot 有已有专家。同步只加载需求子集，其有效行以当前层为界。第 248 次自然 C8 的 prefill/mixed 占 H2D 37.83/40.21 GiB，17.00 GiB 原本就在本层槽。 |
| D2D 复用 | 可用设备 gather 或完全省掉权重拷贝，取决于消费端。 | 第 251 次同调度、同输出 C8，H2D 从 30.40 降到 17.77 GiB，增加 12.61 GiB D2D。提交 32,520→93,486 次，同步 ACL 调用占主机 4.04→7.70 秒，HBM 采样峰值均为 25,558 MB。独立 ABBA 的吞吐为原候选 0.812 倍。逐行、逐字段替换方向已实证回退。 |
| 图和 MTP | Strata 白皮书输出率计入已接受 draft，且有专用缓存、验证及图实现。 | 原版迁移短档 C8 eager 50.11、候选 eager 19.16 token/s。原版图 + MTP2 为 199.70，候选联合模式尚未验收。该第三个值只能展示不同模式的差距。候选 C4 固定调度正向核对通过，候选 PIECEWISE C8/C16 的分歧仍待正确性归因。 |

### 910B 的接口和实测

- 现成 **H2D 批量提交**。冻结源码已有 `csrc/torch_binding.cpp:201` 的 `_C_ascend.swap_blocks_batch`，用 CPU 指针/长度数组提交，CANN batch 分支对 D2D 显式绕过。CANN 9.2.1 镜像头文件和动态库均有 `aclrtMemcpyBatchAsync` / V2。本轮在同一块 910B 上编译 C++ 探针，两笔分散的 4 KiB pinned H2D 均返回 0，写入行和未触及的空洞全部回读一致。它证实接口支持方向，性能和实际扩展绑定要再测。
- **同设备 D2D 批接口有限制**。完全相同两笔地址、大小与目标布局改为同卡 D2D，两代 API 均返回 `107000`，未写入目标行。CANN 官方文档限定该接口的方向。逐条 D2D 已在第 250/251 次真实 W4 权重实验生效。可选方案是 C++ 循环 enqueue 到一个 stream 后统一以事件等待，再与一个真正的 arch22 设备端散拷贝 kernel 比较。
- **异步和重叠能力存在**。旧 910B 上 pinned 1 MiB H2D 的队深 1→8 从 11.21 到 19.16 GiB/s；独立 GEMM 和 copy 的双流样本 7.291→4.793 ms，设备时间线有实际交叠。之前 4 MiB staging ring 反而慢，精确版 91.02 ms 对同步 17.76 ms，约 66.87 ms 花在逐批从 pageable 拷进 staging。预制 pinned 源、NUMA、合并记录和事件粒度须分别测试，不能拿 staging 结果否定所有异步路径。
- **设备端搬运和路由有可参照的实现**。Ascend C `DataCopy` 可用于 GM→UB→GM 的物理行拷贝，按 arch22 的对齐、缓冲和长度选择变体。#22062 在 HiSparse KV 卸载中用设备 resolver 处理驻留映射和 miss，A2 有编译证据，服务结果在 A3，长档仍约回退 5.6%。#21587 的 EPLB TopK→物理映射有 A3 kernel 对照，算子耗时和端到端增益的量级不同。两者可参考设备映射与 launch 合并，不能直接作为普通 W4A8 的已验收实现。
- **A5 可参考编排**。#18604 的源代码使用原生布局锁页 host store、加载流、graph host callback 和固定地址，量化 guard 为 W4A8/W8A8 MXFP。#22737 的双全层池在上一消费事件后提前加载下一层，合并物理相邻段，仍以异步拷贝循环提交。当前镜像无该 `distributed/expert_transfer` 模块。950 量化格式和已验证 ACL graph 路径不能移作 910B 支持声明。

## 最小因果实验与开发选择

| 优先级 | 固定变量与实验 | 通过后才扩展到 |
|---|---|---|
| 1. H2D | 从固定 attr-251 调度再采录 `(layer, epoch, field, src, dst, bytes)` 的符号描述符，用重新分配的 buffer 回放。保持相同源地址类别与字节，分开对照原同步、C++ async 循环、预制 pinned 源和 CANN batch。报告 CPU 提交墙钟、设备 DMA、消费端等待、额外 pinned RSS，单测 4/8/16 KiB 小字段和 packed 大行。 | 沿用现成算子或薄 C++ 绑定。对完整字段、部分失败、取消和重新消费做回归，再移入真实 prefill/mixed。 |
| 2. 卡内散拷 | 同一 D2D 描述符依次测逐条同步、一批异步调用加消费事件、单次 GM→UB→GM 多核 scatter。原始六字段逐字节回读，检查 padding、NZ 物理步长、写入互斥及跨层复用。 | 设备 scatter 相对最好的精确 H2D/mixed 路径有净收益才进入整模。它使用 Vector/UB/GM，必须验证与 GMM 带宽竞争。两段 GMM 的 ready/cold 某些情况已回退。若做原位取址，需独立证实映射与 W4 GMM 兼容。 |
| 3. 去掉全路由回读 | 固定全命中样本先测设备 `logical→slot` 的 fast path，混合样本单测唯一 miss 压缩。若每层读取 miss count 仍串行，单独记录同步成本。维护 generation/epoch，使用槽数据 ready 与计算 consumed 两侧依赖。 | 精确映射和输出通过后再决定用现有算子、Triton NPU 或 Ascend C 融合。现有影子预取 CPU 约 476 ms，可隐藏估计约 44 ms，先降低回读和搬运开销。 |
| 4. 计算核与图 | 对已驻留的数据，做 native B0 与 112 槽物理地址/行数同形状比较。用 `msprof` 系统时间线先算 dispatch、GMM1、激活量化、GMM2、combine 与 Host API 端到端比例，再用 `msprof op` 看有实测差异的 shape、核和利用率。 | C8/C16 图输出分歧单独定位。图与 MTP 的实测 replay、接受率和延迟达标后，进入等 HBM 的正式吞吐矩阵。 |

目前拟复用架构中，优先开发的是预制源和批量 H2D，以及针对卡内复用的设备散拷。W4 GMM 重写只有在去掉搬运干扰后仍观察到可重复的计算核差距才有依据。本次最小 API 探针没有测真实专家吞吐，也没有给任一新算子打性能通过标记。

## 证据和复算

- [Strata 固定版本](https://github.com/Niko1221/Strata/releases/tag/v0.2.25) · [白皮书](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/docs/paper/Strata-Paper.pdf) · [专家装载源码](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/core/expert_source.cpp) · [CUDA prefill](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/prefill/prefill.cpp)。
- [Strata 社区原始记录索引](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/docs/COMMUNITY_BENCHMARKS.md) · [Strata 四路优化 #1524](https://github.com/Niko1221/Strata/pull/1524) · [llama.cpp GPU 缓存 #29887](https://github.com/ggml-org/llama.cpp/pull/29887) · [多用户长上下文 #2275](https://github.com/Niko1221/Strata/issues/2275) · [llama.cpp #24524](https://github.com/ggml-org/llama.cpp/pull/24524) · [llama.cpp #20757](https://github.com/ggml-org/llama.cpp/issues/20757)。
- [Fiddler](https://arxiv.org/abs/2402.07033) · [MoE-Infinity](https://arxiv.org/abs/2401.14361) · [Ostinato](https://arxiv.org/abs/2611.11533) · [华为 MoE-CORE](https://arxiv.org/html/2610.01950v1)。
- [CANN `aclrtMemcpyBatchAsync`](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1957.html) · [Ascend A5 #18604](https://github.com/vllm-project/vllm-ascend/pull/18604) · [跨层流水 #22737](https://github.com/vllm-project/vllm-ascend/pull/22737) · [设备 resolver #22062](https://github.com/vllm-project/vllm-ascend/pull/22062) · [EPLB #21587](https://github.com/vllm-project/vllm-ascend/pull/21587)。
- 本地 [迁移短测](../migration-20261203/VALIDATION-REPORT-20261204.json)、[C4/C8 归因原始证据索引](MIGRATION-ATTRIBUTION.md)、[H2D 和重叠](H2D-PROBE.md)、[锁页 staging](W4-COPY-LIFECYCLE.md)、[ready/cold](W4-READY-COLD.md)、[W4 正确性与计时](W4-G0-TIMING.md)、[图门禁](PIECEWISE-GATE.md)。
- API 复测源 [acl_batch_direction_probe.cpp](acl_batch_direction_probe.cpp)，[原始四行输出](ACL-BATCH-DIRECTION-910B.txt)。在上述镜像内 `source /usr/local/Ascend/cann-9.2.1/set_env.sh`，用 `g++ -std=c++17 -Wall -Wextra -Werror` 加镜像 `x86_64-linux/include`、`x86_64-linux/lib64` 和 `-lascendcl` 即可复现。设备 0 使用实验容器，结束后确认无 NPU 进程。
