# 恢复正确性：三种测试回答三个问题

**新框架复测未观察到任务精度回退。** RULER v2 smoke 中，4 个样本分别走主存和 SSD 路径。8 条记录相对冻结基线和实时重算的任务分差均为 0。6 条记录触及输出预算，整体判定为 WARN，未发现评分下降。该结论限于已测样本。

早期对照关注每一步是否选中同一个 token。人工复核发现，出现差异的序列解码后表达相近；64K 八路检索的目标答案全部正确。文本复核是定性观察，不是语义相似度评分。新框架先核实缓存来源，再以任务得分判断答案质量，同时保留逐 token 对比以定位数值差异。

下表均为单卡 ARM 910B4-1、Qwen3.6-35B-A3B W8A8、GM/GMS 路径。不同批次的提示、输出预算和调度不同，不能合并计算通过率。

| 对照 | 观察 | 限制 |
|---|---|---|
| 原性能矩阵，首轮每档 3 条 × 32 步 | 16K C16 首选一致 94/96，Top10 平均重合 91.35%；64K C8 为 95/96、94.58% | 固定参考前缀，重发时命名空间复用，部分所谓冷请求命中缓存；这是逐步一致性检查，不是任务评分 |
| 分块补丁，串行建库后 SSD 回读 | 两条原失败输入各 32 步均与独立重算一致 | 仅定点回归，没有复测首页性能 |
| 补丁后 64K 八路 | 检索正确 8/8，32 token 全序列一致仅 3/8 | 批形状及建库状态未完全控制，不能判为 SSD 损坏或无损 |
| RULER v2 smoke，四条串行各测两条路径 | 黄金基线、当轮重算、恢复任务分均为 100；8/8 输出完全一致，Top10 集合重合 100% | 两条变量追踪和一条高频词提取达到输出预算，6 条记录 WARN、2 条 PASS，整体 WARN |

[原矩阵复核](../910B-KV卸载阶段复盘-2026-12-28.md) · [串并行对照](../910B-ARM-KV卸载精度归因-2026-12-28.md) · [RULER 指标](../../experiments/ascend910b/kv-offload/mooncake/accuracy-results/ruler-v2-smoke01/metrics.json) · [判定](../../experiments/ascend910b/kv-offload/mooncake/accuracy-results/ruler-v2-smoke01/verdict.json)

## 一个能区分原因的反例

64K 样本 24 第十步，零命中的并发重算选 33，领先次选仅 0.0625；恢复选择 101742，与串行原生相同。沿用并发建库的状态，单条回读与单条重算输出完全一致，但 Top10 分数逐项相同为 0/32。输出一致并不意味着分布相同；仅保存十个候选也无法重建全词表 KL 散度。

## 验证顺序

1. [冻结输入](../../experiments/ascend910b/kv-offload/mooncake/accuracy/prepare.py)：固定词表、权重、tokenizer 和生成预算。`vt`、`qa_2`、`cwe` 分别为 30、32、120 token。使用 [RULER 评分](../../experiments/ascend910b/kv-offload/mooncake/accuracy/scoring.py)，不把六位码当业务精度。
2. [先审来源](../../experiments/ascend910b/kv-offload/mooncake/accuracy/audit.py)：GM 禁止缓存命中，候选必须有外部加载，SSD 要有读操作和引擎读量。证据不足时 `INVALID`，不得解释成通过。
3. [再比答案](../../experiments/ascend910b/kv-offload/mooncake/accuracy/compare.py)：区分冻结 golden 与实时 control。按共同前缀比较到首次分叉，检查双向 Top5、Top10 集合和共同候选 logprob 误差。任务得分下降与候选变化分开判定。
4. [受限复测](../../experiments/ascend910b/kv-offload/mooncake/accuracy/runner.py)：lite 16 条并发提交、4 条串行，服务上限 8；并发首轮只有 golden，最多选择四条异常追加实时配对。公开快照只有 smoke，没有 lite 实机结论。
