# 910B 专家缓存与流式加载调研计划（2026-12-04）

目标是在同一块 910B4-1 上找出 W4A8 卸载路径在 C4 以上的正确性和吞吐损失来源，判断省下的 HBM 能否换成满足延迟要求的并发。本文是调研设计，本轮未修改引擎或执行新性能试验。

## 版本与实物

- 12 月 4 日核对 GitHub 默认分支 `main` 的 HEAD 与最新正式发布 `v0.2.25` 的 peeled tag，均为 `781d7d55abe30e99eb9394a8601f68536cf99f6c`。发布版的 Qwen 引擎为 0.1.73。旧冻结提交 `13eedf552417a6a791a7d13c6597e24300ee3a09` 到该 HEAD 的 GitHub Compare 为 ahead 3806；提交数包括其他模型、前端等。源码主体移入 `engine/`。本地 `Strata` 保留旧工作树，新增 `research/upstream-20261204` 引用。完整 fetch 遇到 early EOF，后以浅取获取新提交；两个端点可比，完整中间历史未同步。
- 910B 实物取自 `x86-lab` 的 `project/round2/routing-242-src`。`binding.py` SHA256 以 `3d519722` 开头，`storage.py` 以 `76a5dc74` 开头，与冻结候选吻合。另有仅用于分段图诊断的 `piecewise-246-src`，比较算法前必须标注使用哪个 overlay。
- 12 月 4 日同 checkpoint、8 GiB KV 预算、1024/32 短测：C8 原版 eager / 112 槽 eager 为 50.11 / 19.16 输出 token/s；就绪整卡 HBM 分别 34865 / 24873 MiB，差 9992 MiB。原版 graph+MTP2 的 C8 为 199.70。C4/C8/C16 候选与原版 eager 的文本匹配为 1/4、3/8、3/16。各档仅一轮，自然组批，缺少 stock 重复对照；同一根因以及正式净非 KV 峰值均待验证。[迁移原始报告](migration-20261203/VALIDATION-REPORT-20261204.json)

## 源码对照与投资顺序

| 上游机制和定位 | 与当前 910B 的差异 | 调研判断 |
|---|---|---|
| 新增 `engine/include/strata/core/device_hits_plan.hpp` 和 `device_hits_plan_test.cpp`。部分驻留时生成命中分组、token 与展开行映射，测试逐项检查命中恰好出现一次。`expert_source.cpp` 的 `device_hits_only` 路径区分 host 与 device 规划。 | `binding.py:128` 将完整 Top-K 张量发回 CPU 并转列表。主机还需要精确 miss 和备选物理槽。 | 优先验证**只将唯一缺失 ID 传回主机**。先用现有 NPU 张量算子实现映射并量测同步开销。近似 tail skip、权重重归一会改变模型语义，排除出精确候选。 |
| `expert_cache.cpp` 的 `fill_slot` 按槽容量约束物理拷贝，并处理短拷贝后的有限尾部。新版还区分 shrink 的 unmap/release 失败。`expert_source.cpp` 扩展了 `pin_cache_complement` 和主机内存预算处理。 | `storage.py:85` 每个 miss 同步一次，再按字段写 staging 和物理槽。`copy_runs` 已能按字段合并连续行。ModelSlim 的权重、scale/bias、NZ 物理布局与上游 blob 不同。 | 第一项搬运实验为**同批 miss 一次准备、多槽提交**。将布局检查提前至绑定，直接从预排好的主存物理行读取，保留原生 GMM 所需的字段地址、大小和对齐。尾部及失败处理作为差分测试；512 字节清零规则只属于上游实现。 |
| 新增 `adapt_coverage_rules_test.cpp`，覆盖率区间的默认策略依 CUDA/HIP 而异。`ForesightSwap` 在旧版已存在，头文件为纯改名；最新 `foresight_swap_from_env` 与 device plan/hits 有显式互斥。 | 当前按层 112 槽 LRU，整步保护，共享超槽回退池。旧路由回放中 LFU、固定热集与 LRU 接近，Belady 只覆盖可缓存批。 | 先算 **prefill / mixed 回退流量占比**与各层边际收益，再试等总字节的非均匀层预算。不要把 15%–65% 的上游覆盖区间当成 910B 默认阈值。 |
| `RouterLookahead::run` 使用后台工作线程、读前门控和 BF16 多行点积，x86 路径按 AVX 能力分派。预测、入缓存和真正被消费是不同事件。 | 旧板 W4 C8 影子实验累计 CPU 预测约 476 ms，可隐藏传输估计约 44 ms；预取未实发。新主机换为 x86。 | 延后实发，先测预转换 router、独立工作线程、过期丢弃的**纯影子**版本，以晚到和争抢后的净节省决定去留。 |
| `expert_residency.hpp` 移动目录但 blob 未变；新版本还有 Ling、Intel kernel 和 Inkling 弹性 KV 的发布改进。 | 本项目为单卡 arch22、原生 W4A8、MRV2。专家回退池、KV、图池共同消耗 HBM。 | 没有足以整体 cherry-pick 的证据。容量分支先测真实显存峰值；动态借槽只有在证明容量受限且地址在图生命周期稳定后再立项。 |

定位依据：[上游发布说明](https://github.com/Niko1221/Strata/releases/tag/v0.2.25) · [精确提交下的缓存实现](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/core/expert_cache.cpp) · [专家来源、预测和规划](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/core/expert_source.cpp) · [命中规划测试](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/core/device_hits_plan_test.cpp) · [覆盖率策略测试](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/src/core/adapt_coverage_rules_test.cpp)。

## 实验任务与判定

| 顺序 | 对照、操作与交付 | 继续或停止的依据 |
|---|---|---|
| P0 定位第一个分歧 | 固定镜像、权重、种子、冻结混合语料与输出长度。先 C4，后 C8/C16；同一配置重复 stock↔stock、candidate↔candidate，再交叉复跑 stock↔candidate。记录每步 request→batch row、token/position、prefill 切分、调度顺序。对首个不一致前缀做 teacher forcing，比较同输入下 logits/top1/前两名间距、40 层有序 Top-K/权重、物理槽反查、分组行序、MoE 输出以及 GDN/KV。交付逐步差异表、可回放最小样本和相同调度的对照。 | 原版自比有波动时先量化组批噪声；固定前缀与布局仍出现候选特有分歧才归因于迁移实现。定位到行置换、槽代次、权重布局或消费顺序时先修该处并回归，满足原 G0/G1 后进入收益评估。旧机分段图与新机 eager 的输出分歧不能视为同一故障。 |
| P1 拆解关键路径（可与 P0 离线并行） | 用冻结 trace 单独标记 prefill/mixed/decode、请求数、逐层唯一专家与 miss；对账 `miss×物理字节`、fallback 流量、ACL 调用数。上板用短采样窗口分解路由 D2H、CPU 列表/规划、staging、DMA、等待、GMM 和 combine；同时采 CPU 单调时钟与设备事件。交付 C4/C8/C16 时间表、每层 H2D 账和未解释时间。 | 用整步墙钟和未隐藏等待给后续实验排次序。历史流量、累计 DMA 或命中率单独不能证明吞吐收益。 |
| P2 精确搬运与映射消融 | 同一 trace、112 槽、相同 W4 字段与原生算子，依次测 A 现版、B 只批量 miss、C 只设备命中规划、D 两者组合。先单层包含全命中、全漏、重复 ID、超槽、跨层、空组、失败重试和同槽在途重用，再跑整模。保存每个字段物理 hash、logical→slot→row 回译和事件序。异步原型必须有 copy-ready/compute-consumed 两侧依赖。 | 零丢专家、零重复消费、字节可核对。只有独立重复的关键路径改善且未破坏正确性才保留；若设备去重本身引入同步或比原版慢，保留主机规划。上一轮 pinned staging 91.02 ms 对同步 17.76 ms，不重复相同设计。[搬运探针](round2/W4-COPY-LIFECYCLE.md) |
| P3 超槽流量、预算与预测 | 对共享回退池按来源分账，比较精确 H2D 与从已驻留槽 D2D 补入同一逻辑池的混合方案；包括 D2D 发起数、覆盖冲突和旧层失效。再以相同总物理槽字节、层最小保底和独立训练/测评轨迹做预算分配，对照均匀 LRU。预测独立消融，记录有用且按时、过期、误取、额外字节、CPU 成本及对真实需求的影响。 | 优先改善 prefill 尾延迟。从离线无净收益的策略直接退出；估算可隐藏时间超过新增 CPU、DMA 和争抢且实板复核才开启有界预取。历史 ready/cold 双组方案长 prefill 约慢 2.9 倍，不默认拆组。[旧槽策略](round2/ROUTE-REPLAY.md) · [拆组结果](round2/W4-READY-COLD.md) · [预测证据](round2/ROUTER-SHADOW.md) |
| P4 图、MTP 和正式复验 | 沿用 OpenSpec 5.2–5.5。先原版/候选 × eager/PIECEWISE、MTP 关，再以相同 checkpoint 检查候选 MTP1/2、接受/拒绝与状态回滚。C4/MTP2 target 为 3/6/9/12，另并入 draft 1..4；C16 并入 1..16 与 3..48 的三倍数。逐档保存 target 与 draft 实际 exact/padded/eager 分派、replay 和提交 token。通过后按原定义跑三轮 AB/BA、M1 等 KV 与 M2 等 HBM。 | 用原 G2 的净非 KV 运行峰值 ≥20% 且 ≥8 GiB；G3 至少两主格含 C8 吞吐 ≥10% 提升，并满足原尾延迟与其余主格条件。走容量路线按 G4 在基线 C4 延迟包络下同时达到 ≥1.5 倍和 ≥8 并发。保持 G1/G5/G6 及整体公式；失败分支记录 FAIL/NOT_RUN。 |

第一批交付应为 P0 的 C4 首分歧复现与 P1 的 C8 耗时/字节表。其后只开发能解释已测瓶颈的一种 P2 变体。所有新候选单独冻结 SHA 与输入，正式样本继续沿用现有任务清单。 [OpenSpec 任务与验收](../../openspec/changes/optimize-strata-expert-streaming-ascend910b/tasks.md)
