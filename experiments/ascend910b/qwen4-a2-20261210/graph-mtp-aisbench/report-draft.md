# Qwen4-35B-A3B W4A8 图模式与 MTP 性能报告草稿

本文记录测试口径和产物索引。覆盖和性能表随正式轮次更新，完整报告以所有阶段结束后核对的证据为准。

## 环境与对照

`a2-lab` 单颗 Ascend 910B4-1，64 GiB HBM，HDK 26.1.1。vLLM Ascend 专用镜像 `sha256:bd18973e7c9131dc6ce75437fb41178314becddecdcb71f313190c12d325ddd1`，容器 CANN 9.3.0.P253，服务端 vLLM `65ada0c40`，插件 `1557e5b95`。客户端使用 AISBench `3.1.20260630`，通过同机回环向 `/v1/completions` 发流式请求。检查点为本机 `Eco-Tech/Qwen4-35B-A3B-w4a8`，固定 BF16、TP1、纯文本、分块 prefill，关闭前缀缓存。A 为 eager，B 为 `FULL_DECODE_ONLY`，C 在 B 上叠加 MTP3。

并发 1 各档共用 `max_model_len=135168` 和 `max_num_seqs=1`。首次 `max_num_seqs=8` 在 MRV2 `RequestState.all_token_ids` 的 4,325,376 字节锁页分配处失败。扩并发批次按长度档使用独立且三组共同的上下文和活跃序列上限，因此按同一长度和并发做模式配对。启动脚本、日志和错误见下方原始证据。

## 采集与验收

输入为 1,024、8,192、16,384、32,768、65,536、131,072 token。输出逐条固定 1,024 token。样本来自主机软件文档，使用固定种子和 tokenizer 校准，负载可由数据集哈希复核。同一长度和并发下，各配置使用相同的文本序列。预热运行与正式窗口分别归档，正式窗口关闭 profiler。

每轮同时核对 AISBench 逐请求记录、服务端 usage、原生汇总中的成功数和 token 总数，以及服务日志中的实际执行模式。32K 图模式 + MTP3 首轮在完整生成结果后遇到 AISBench 退出码 2。单列保留该退出码，核对 8 条请求与原生汇总结果后计入有效结果。表内延迟从原生明细引用的 SQLite 时间戳计算，对照原生 CSV 的中位数复核。ITL 为 AISBench 的相邻流式增量间隔，MTP 下一个增量可能携带多个 token。TPOT 使用输出 token 数作分母。P99 在小样本格仅描述观测尾部。

MTP 指标以正式窗口前后 Prometheus 计数器差值计算。位置接受率以总 draft 次数为分母。HBM、CPU、主机内存、可采的 KV 与运行队列指标来自周期采样。早期格若没有周期 KV 指标，引用已有服务日志或标明缺测。

## 查看结果和复现

- [覆盖与配对对比表](tables.md)
- [逐轮汇总 CSV](summary.csv)
- [首个正式测试格原始数据](first-formal/r1/)
- [任务计划](../graph-mtp-aisbench-plan.md)
- [数据集清单](dataset-manifest.json)与[定长验收脚本](verify_cell.py)
- [服务脚本](serve.sh)、[AISBench 驱动](run_cell.sh)与[汇总脚本](summarize.py)

服务器证据目录为 `~/qwen4-graph-mtp-aisbench`。归档工作在并发 1、扩并发和独立 profiler 任务之后执行。

首轮 C 模式六档原生 CSV、JSON、逐请求 JSONL 和 SQLite 时间戳已同步到 [verified-runs](verified-runs/)。[模式证据审计](runtime-audit.json)已逐轮核对图捕获、正式窗口中的 FULL Decode 记录与非零 MTP draft 计数。

[覆盖审计 CSV](coverage.csv)逐项列出全部 117 个计划轮次，区分运行中、待执行、启动或预检失败和已核验。32K 首轮的原始编排状态会保留；原生结果与执行模式均核对通过后，审计列标为已核验。

逐请求校验也按样本序号逐字比对 AISBench 实际发送的文本。防止两组输入 token 总数相同却实际使用不同文本。

## 更新后的验收口径

后续正式验收仅使用 `FULL_DECODE_ONLY` + MTP3。已有 eager 数值作为历史记录保留。六档输入与原并发档位保留，每格三轮，共 39 个 Graph + MTP3 计划轮次。128K 等并发 1 继续使用 135,168 token 上限。

当前镜像的 `decode_cudagraph_capture_request_sizes` 接收请求数。MTP3 目标模型每条请求的验证宽度为 4 token，因此并发 2、4、8 分别配置请求尺寸 1..2、1..4、1..8，目标模型捕捉尺寸分别为 `[4,8]`、`[4,8,12,16]`、`[4,8,12,16,20,24,28,32]`。验收核对目标尺寸覆盖、正式窗口中的 FULL Decode 记录与 MTP draft 计数。1,024 token 输出作为每条请求的生成长度独立核验。并发 4 的启动日志报告已捕捉 4 个目标图，图诊断列表同时包含草稿模型的小尺寸图。
