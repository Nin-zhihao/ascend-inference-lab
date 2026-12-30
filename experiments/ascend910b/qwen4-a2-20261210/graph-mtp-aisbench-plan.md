# Qwen4 A2 图模式与 MTP 性能验证计划

## 目标与现有环境

在 `a2-lab` 上用 AISBench 对比 eager、Decode 图模式与 Decode 图模式加 MTP。输入分别为 1,024、8,192、16,384、32,768、65,536、131,072 token，每条输出固定为 1,024 token。产物包含原始逐请求数据、AISBench 原生汇总、可横向对比的总表和中文性能报告。

服务器目前可见一张空闲的 64 GiB 910B4-1。沿用上次验证的 vLLM Ascend 镜像 digest `bd18973e7c9131dc6ce75437fb41178314becddecdcb71f313190c12d325ddd1`、容器 CANN 9.3.0.P253、HDK 26.1.1 和本机 W4A8 检查点。权重配置声明一个 MTP 层，索引中可见 `mtp.*` 权重。AISBench 使用已安装版本 `3.1.20260630`，入口为 `~/workspace/.venv/bin/ais_bench`。官方 A2 合设示例为 TP=2、`FULL_DECODE_ONLY` 加三 token MTP。本轮单卡适配自上次通过验证的启动参数。参考[官方指南第 5.1、8.1 节](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen4-35B-A3B.html#51)。

## 1. 部署和逐级验证

1. 复用上一轮 `evidence/container.sh`、`evidence/serve.sh` 的设备映射、只读权重挂载和内存修复，换成本轮独立容器名及挂载目录。仅绑定本机回环。记录 `npu-smi`、镜像与软件版本、初始可用 HBM、端口与设备占用。三个配置串行运行，共用权重与参数，每次重启后确认前一轮进程已退出。
2. 三组共用 TP=1、纯文本、BF16、Ascend W4A8、`--engram-config.cpu_offload false`、`memlock=unlimited`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True`、关闭前缀缓存、`--enable-chunked-prefill`。初始 `--max-model-len 135168 --max-num-batched-tokens 4096 --max-num-seqs 8 --gpu-memory-utilization 0.94`，保留上次其余已验证的设置并归档引擎实际生效值。128K 输入加 1K 输出为 132,096 token，135,168 给内部保留留出余量。若需要调低批 token 预算等共同参数，重跑受影响的匹配用例。

| 配置 | 启动开关 |
| --- | --- |
| A · eager | `--enforce-eager`，省略 MTP |
| B · 图模式 | 去掉 `--enforce-eager`，`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8]}'` |
| C · 图模式 + MTP3 | 与 B 相同，加入 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` |

3. 每次启动检查 `/health`、`/v1/models`、短聊天功能探针。图模式需要有实际 ACL Graph capture 和正式请求的 replay 证据，启动日志配合已装镜像的 `--observability-config.cudagraph_metrics true`、图诊断统计或独立 trace 核查。MTP 需要验证运行时加载了对应权重，且请求前后 Prometheus draft 计数增量大于 0，同时保留 accepted 计数与分位置接受率。接受 token 为 0 时保留结果并解释。图回退和逐请求 preemption 纳入异常记录。
4. 开始正式压测前，每组按 1K → 8K → 16K → 32K → 64K → 128K 做并发 1、完整 1,024 输出的预检，记录每档 TTFT、总耗时、KV/HBM、实际执行模式。上一轮 eager 的 KV 容量日志为 178,468 token，仅供估算。三组各用实际启动后的 KV 容量、块取整、MTP 额外空间和实测队列作为并发准入条件。若图捕获显存不足，先检查是否只需缩小 capture sizes 或共同的 prefill 批量。MTP3 失败时留存根因，必要时测 MTP1 并单列。若单卡 128K 并发 1 仍无法稳定完成，标记具体模式与错误，继续其他可运行项。双卡复测需第二个可用 910B 设备，使用独立结果表。

## 2. AISBench 定长和执行矩阵

- 使用本机安装包的 `VLLMCustomAPI` 流式 `/v1/completions` 与 positional Python config，模型配置设 `stream=True`、`request_rate=0`、`use_timestamp=False`、`batch_size=C`、`retry=1`（安装版执行一次尝试）。设 `max_out_len=1024`、`temperature=0`、`ignore_eos=True`、`stream_options.include_usage=true`。先用 `--dry-run` 校验配置，再实际跑一条查看请求体、usage、明细落盘字段。
- 固定一份可复现的自然文本样本集和样本顺序，保留生成脚本、种子 42、tokenizer 版本及数据哈希。用服务实际 tokenizer 或 `/tokenize` 核对文本，逐条校准长度并用 completions 的最终 `usage.prompt_tokens` 复核。已装版本的 `synthetic_gen_tokenid` 会将随机 ID 解码成文本再送给服务，生成时的 `RequestSize` 无法担保最终输入长度。可用固定 token ID 数组作为定长备用路径，前提是 AISBench 适配器实测原样发送，服务返回的 usage 一致。使用自然文本保留可解释的 MTP 接受率，同一比较格各模式复用完全相同的 prompt，测量报告注明数据分布。
- 正式格执行前做一轮对应长度和并发的预热，短请求至少 4 条，长请求至少覆盖一整个并发批次。确认当前路径已完成首次编译，测速前后各抓一次 `/metrics`，同时采集 5 秒粒度 NPU、主机内存和 CPU。每格计划 3 个独立重复，按轮次轮换 A/B/C 的执行顺序。每轮并发 1/2/4/8 分别提交 8/12/16/24 条正式请求。根据预检时间给每格设置硬超时，超时轮保留原始输出，以新目录重跑。第一轮跑完后据实估算三轮总耗时。

| 输入 token | 输出 token | 每个配置的并发档位 |
| ---: | ---: | --- |
| 1,024 | 1,024 | 1、4、8 |
| 8,192 | 1,024 | 1、4、8 |
| 16,384 | 1,024 | 1、4 |
| 32,768 | 1,024 | 1、2 |
| 65,536 | 1,024 | 1、2，后者需通过容量及稳定性预检 |
| 131,072 | 1,024 | 1 |

先拿到三种配置、六档长度的并发 1 结果，再扩展并发。全矩阵最多 39 个配置格、117 轮。按并发和长度成对比较，只在同一负载和共同配置下计算 B/A（图模式收益）、C/B（MTP 增量）、C/A（整体收益）。

命令模板如下。每个 run config 固定一个模式、输入长度、并发与轮次。`W` 表示该格的 AISBench 预热请求数。

```bash
AIS="$HOME/workspace/.venv/bin/ais_bench"
"$AIS" "$RUN_CONFIG" --mode perf --dry-run --work-dir "$RUN_DIR"
timeout --signal=INT --kill-after=30s "${LIMIT_SECONDS}s" \
  "$AIS" "$RUN_CONFIG" --mode perf --work-dir "$RUN_DIR" \
  --num-prompts "$N" --num-warmups "$W" --max-num-workers 1
```

先核验本地 AISBench 的 warmup 路径和正式计时边界。如果预热未覆盖该格的同款长度和并发，改由外部驱动预热，并在正式 AISBench 命令中使用 `--num-warmups 0`。原始明细和汇总保留 AISBench 生成的完整目录结构。

## 3. 报告及验收

- 每格保留 AISBench 原生 `performances/` 下的汇总 JSON、CSV 和 `*_details.jsonl`，失败时保留 `*_failed.jsonl`，再附 stdout、服务端日志、配置、prompt 与环境清单、硬件采样、请求前后 Prometheus 快照。用逐请求记录与服务 `usage` 核对每条实际输入、输出长度。无法在 AISBench 明细中直接核实字段时，补同一请求 ID 的 usage 记录，复核后才能计入有效样本。
- 总表列每轮样本数、成功、失败、长度违规、预热与正式耗时、请求吞吐、输入及输出 token/s、总 token/s、TTFT、TPOT、ITL、E2E 的 mean/P50/P95/P99、HBM 峰值、KV 占用、排队和 preemption。报告同时给出轮间波动以及 B/A、C/B、C/A 的同条件差值。小样本的 P99 标为描述值。MTP 统计至少报告 `accepted_tokens / draft_tokens`、`accepted_tokens / drafts` 及分位置接受率。Prometheus 取正式窗口前后差分，口径和采样边界入档。
- 有效性能格要求全部正式请求成功、实际输入满足对应档位、实际输出逐条等于 1,024，并有该模式生效证据。故障、跳过和长度不合格的格继续留在覆盖表，带错误、调整和重试记录。完整结论按六个长度逐档说明三模式覆盖情况。若达到单卡资源边界，报告列出未完成格及所需资源。
- AISBench 正式跑分期间关闭 profiler。另选 1K 与 128K 或实际可跑的最长档，用镜像内置 Torch NPU Profiler 按 CANNbot 的 Level1 + PipeUtilization 采样，覆盖 prefill 和至少 10 个稳态 decode step，验证 `kernel_details.csv`、`op_statistic.csv` 和 trace。分块 prefill 如需区分多个 step，以 trace 实际覆盖为准。若图 replay 与 profiler 有兼容问题，报告记录证据边界。最终停止本轮容器并确认设备回落到空闲状态。

参考 [AISBench 官方仓库](https://github.com/AISBench/benchmark) 和 [CANNbot 推理性能采集规范](https://github.com/hicann/cannbot-skills/blob/master/model/model-infer-profiling/SKILL.md)。

## 后续验收口径更新

正式验收只跑 `FULL_DECODE_ONLY` + MTP3，保留六档输入、固定 1,024 输出 token、原计划并发档位和三轮重复。此前 eager 对照归入历史数据。

固定镜像使用 `decode_cudagraph_capture_request_sizes` 配置请求数。MTP3 目标模型使用四 token 验证宽度，因此并发 4 时配置请求数 `[1,2,3,4]`，目标 Decode 捕捉 token 尺寸为 `[4,8,12,16]`。其他并发采用 `4 × (1..并发)`，运行时检查实际捕捉与回放。正式验收矩阵为 13 格 × 3 轮，见 [当前覆盖表](graph-mtp-aisbench/coverage.csv)。
