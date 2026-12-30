# 可复算的数据边界

从根目录执行 `python benchmarks/plots/render.py`，生成 [汇总](results/summary.csv) 和八张 SVG。使用 Python 3.13、Matplotlib 3.11.2、自带 DejaVu Sans，字体转路径。`--check` 逐字节核对，不写文件。不同 Matplotlib 或 FreeType 版本可能改变 SVG。无需 NPU 或模型。

## 数据来源

[arm.csv](results/arm.csv) 是 2026-12-28 ARM 复核表的列投影，保留原精度，去掉运行目录和内部编号。每行是一次服务运行的汇总，不是请求明细。E2 为八档单轮，E5 为两档三轮。原 CSV 不随仓库发布，摘要供持有原材料者核对：

| 来源 | 行数 | 原文件 SHA-256 |
|---|---:|---|
| 独立复测.csv | 12 | `be1462317ec1cc70724c5346c7c4e61a0e7499df34a389a446fbfe7b968ca604` |
| 研发初筛.csv | 16 | `aaf439a444168d481df0390d036d0691e505f20ca51b2b11df8fce8aec5b7d42` |

[矩阵配置](../experiments/ascend910b/kv-offload/mooncake/configs/matrix.json) 包含其他平台及未纳入的组合。以 [ARM 选择器](../experiments/ascend910b/kv-offload/mooncake/arm-smoke/repeat.py) 的过滤和容量覆盖为准。统计见 [matrix_stats.py](../experiments/ascend910b/kv-offload/mooncake/matrix_stats.py) 与 [matrix_report.py](../experiments/ascend910b/kv-offload/mooncake/matrix_report.py)。

每轮续问吞吐为续问输出总数除以各组续问窗口时长之和。整轮分子还含首答，分母包括首问、等待及续问。延迟为客户端请求均值，P95 为轮内分位数，无法从汇总反推请求分布。绝对值分别取中位数；Δ% 为同轮 `100 × (GMS / GM − 1)` 的中位数，延迟负值表示缩短。旧表的“缩短”使用相反符号。先配对再取中位数，不能用首页两个四舍五入的数相除代替。外部比例用外部 token 除以输入总数，不用包含本地命中的总复用率。

[moe.csv](results/moe.csv) 为 [W8 分页报告](../docs/910B-W8专家分页社区复现-2026-12-12.md) 的显示值摘录，仅供图内同组比较。两位小数不足以重建原始窗口。其他方向的报告摘录、精度状态与代码见[成果索引](../docs/overview.md)。
