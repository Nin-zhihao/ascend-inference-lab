# KV 卸载轻量精度评测

该目录提供 L0 `smoke` 和 L1 `lite` 的冻结样本、RULER 任务评分、KV 来源审计、输出差异比较和报告生成。

## 使用

```powershell
python -m uv sync --project accuracy
& accuracy/.venv/Scripts/python.exe -m accuracy.prepare --profile smoke
& accuracy/.venv/Scripts/python.exe -m accuracy.prepare --profile lite
& accuracy/.venv/Scripts/python.exe -m unittest accuracy.test_accuracy
& accuracy/.venv/Scripts/python.exe -m accuracy.runner --profile lite --dry-run
& accuracy/.venv/Scripts/python.exe -m accuracy.runner --profile smoke
```

从 `mooncake` 目录执行。`--dry-run` 使用固定模拟日志，整体状态始终为 `INVALID`，不会连接远端或冻结基线。实机运行前先读 [CPU 异常与实验绑核](../../../../../docs/910B-CPU异常与实验绑核.md)。运行器通过 SSH 别名 `arm-lab.invalid` 使用卡 3，分阶段持有 `arm-board.lock`，仅启动和停止本轮的隔离容器。宿主任务和容器均限定为 `0-7,12-31`。

## 数据与判定

仅加载 `datasets/manifests/ruler-v2/`。首次生成需要 `references` 下与固定摘要一致的 RULER 源码、`english_words.json`、HotpotQA 和模型 tokenizer。LFS 指针或词表摘要异常会阻断生成。旧回退清单和六位码结果仅供历史追溯。已冻结的清单只校验，不重新抽样。模型、权重、数据或 tokenizer 更新需显式更新版本并使用新清单。首次运行将审计有效的 GM 全量重算结果按清单摘要写入 `datasets/frozen/`，后续只重算四条串行对照。

`smoke` 串行比较四条样本的主存与 SSD 两条路径。`lite` 先并发提交 16 条（服务上限 8），再串行执行四条；并发样本没有当轮配对时只与 golden 比较。仅 `lite` 自动复测最多四条异常样本，分别执行 GM、GMS 串行和并发回放。仅一条异常时，另用独立命名空间回放同一输入以形成并发。`FLAKY` 计入整体 `WARN`。用满官方输出预算会告警，不单独认定答案退化。

`accuracy-results/<运行编号>/report.md` 汇总判定。`samples.jsonl` 保存原始输出、Top10、来源和得分；`metrics.json` 保存配对差异。`logs/` 保留服务日志及请求前后的原始计数。按请求 ID 查询加载量，并用 Prometheus 批次增量核对 token 守恒。SSD 路径同时要求 Mooncake 读操作和 EngineCore 实际读字节增长；并发证据仅到批次级，不能证明每条请求分别读盘。错误计数来自日志匹配，不等同于逐字节 KV 校验。`INVALID` 不用于精度结论，`PASS` 也不代表统计性无损。
