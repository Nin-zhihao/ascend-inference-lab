# 实验索引

首页展示两档有逐轮数据的高并发结果。表中链接展开对应环境、基线、实现、统计窗口与限制。任务正确不表示生成序列相同。

| 方向及入口 | 对照与证据 | 结论与代价 |
|---|---|---|
| [ARM KV 分级](kv-offloading/README.md) | 910B4-1，Qwen3.6 W8A8，GM 对 GMS，[八档单轮及两档三轮](../benchmarks/results/arm.csv) | 16K C16、64K C8 续问吞吐分别增加 69.52%、157.73%；占用更多主存。原矩阵有 token 差异 |
| [恢复验证](kv-offloading/accuracy.md) | [调度分块](engineering/alignment.md)与[存储缓冲](engineering/storage.md)，串行与并发分开 | 64K 八路检索全部正确，部分序列不同。独立 RULER v2 smoke 复测未观察到任务精度回退 |
| [专家分页](moe-offloading.md) | 910B4-1，SGLang W8A8，[主机同步与全驻留两种基线](../benchmarks/results/moe.csv) | C4 一轮两批稳态提升至 6.59 倍，C8 五批整轮仍慢于全驻留，序列未对齐 |
| [图与预测](graph-and-mtp.md) | 910B，vLLM-Ascend W4A8，[单轮短答矩阵](../experiments/ascend910b/round2/W4-STOCK-MODES.md) | C16 图模式 259.72 tok/s，加 MTP2 后 244.25；额外草稿成本，缺配对精度 |
| [量化与多卡](quantization.md) | 检查点审计、异构执行与 950PR 基线配置 | 仅展示可核对的实现和限制，不给出跨模型加速比 |

## 来源与归档

Mooncake 提供分级存储，vLLM-Ascend 提供运行时与设备执行能力，RULER 提供任务和评分逻辑。专家分页参考 SGLang 社区工作，见[实现对照](910B-W8专家分页社区复现-2026-12-12.md)。本仓库的工作集中在适配补丁、负载构造、缓存审计和对照分析。第三方代码与权重的使用条件需分别核对。

[原始目录清单](../archive/documents.csv)按基线提交 c94247b 的 115 份 Markdown 分类。A 为重点成果，B 为原理和实现，C 为复现配置，D 为历史实验和失败案例，E 为操作说明与开发约束，F 为已被后续材料取代的旧稿。保留原路径以兼容脚本。历史报告中的运行标签、日志名和未附表格仅标识来源，不是公开下载入口。OpenSpec 中的目标与验收条件不是实测结果。

[复现指南](reproduction.md) · [数据定义](../benchmarks/README.md) · [待补证据](roadmap.md)
