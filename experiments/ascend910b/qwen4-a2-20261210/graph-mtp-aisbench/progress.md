# 图模式和 MTP 的 AISBench 阶段记录

完整计划见 [测试方案](../graph-mtp-aisbench-plan.md)。此页记录首个正式测试格，完整对比待其他测试格结束后生成。

服务器 `a2-lab` 上的工作目录为 `~/qwen4-graph-mtp-aisbench`。单卡 TP=1，配置的最大上下文为 135,168 token。设 `max_num_seqs=8` 时，MRV2 在初始化 `RequestState.all_token_ids` 时申请 4,325,376 字节锁页内存失败。将三种配置的序列上限暂设为 1，先跑完整的六档并发 1 矩阵。此配置下图模式 + MTP3 完成实际图捕获，运行日志记录 `FULL` Decode。AISBench 样本由本机软件文档生成，并缓存固定文本和哈希。

| 配置 | 输入/输出 token | 并发 | 成功数 | 聚合输出吞吐 | TTFT P50 | TPOT P50 | E2E P50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 图模式 + MTP3 | 1,024 / 1,024 | 1 | 8/8 | 88.36 token/s | 146.7 ms | 11.0 ms | 11.38 s |

正式窗口产生 3,414 次 draft、10,242 个候选、接受 4,776 个，接受率 46.63%。服务端 usage 核对 8 条请求均满足固定长度。原生首轮 CSV 使用 AISBench 默认分位列，后续配置已加 P95。

[首个正式运行的原始数据](first-formal/r1/) · [启动日志](preflight-C-seq1.log)

首轮图模式 + MTP3 的 1K、8K、16K 三格均通过验收，各 8 / 8 条请求，实际输出均为 1,024 token。逐轮分位、MTP 差分与吞吐见 [阶段汇总 CSV](summary.csv)。ITL 沿用 AISBench 的流式响应块计时。MTP 一次响应块可能包含多个 token，解读逐输出 token 的速度时同时参考 TPOT。

扩并发阶段已排在并发 1 矩阵之后。每个长度区间使用三模式共有的上下文上限，以降低 MRV2 启动时的锁页内存需求，并为各区间保留独立配置。独立 profiler 及归档排在正式跑分之后。

8K 并发 8 首轮完成 24/24，输出吞吐 333.63 token/s，TTFT P95 6.14 s，MTP 接受率 48.13%。捕捉覆盖到 32 token，并确认正式请求回放。原始结果位于 `verified-runs/C/8192/c8/r1/`。工作区旧版 `coverage.csv` 正在被其他进程使用，当前快照见 [coverage-current.csv](coverage-current.csv)。
