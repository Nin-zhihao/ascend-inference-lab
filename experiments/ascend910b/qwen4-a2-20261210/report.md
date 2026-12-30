# Qwen4-35B-A3B W4A8 在 Ascend 910B4-1 上的推理性能报告

测试日期为 2026 年 12 月 10 日。主机为 `a2-lab`。

## 验证范围

使用本机 ModelScope 缓存中的 `Eco-Tech/Qwen4-35B-A3B-w4a8` 和预装的 `quay.io/ascend/vllm-ascend:qwen4-35b-a3b`。权重索引引用 14 个分片，共 48,859,782,728 字节，逐个核对了文件长度与 safetensors 头部声明。服务只绑定 `127.0.0.1:18440`。`GET /health`、`GET /v1/models` 和 `POST /v1/chat/completions` 均返回 HTTP 200。聊天探针要求只回答 `17 + 25` 的结果，模型返回 `42` 并正常结束。

官方 Docker 示例使用两张卡，合设示例为 TP=2、图模式、最长上下文 140,000。服务器仅枚举到一张卡，本次实测为 **TP=1、eager、纯文本、最长上下文 2,048**，可用作这台机器的单卡基线。双卡、图模式、长上下文、工具调用、多模态和任务集精度均未实测。参考[部署指南](https://docs.vllm.ai/projects/ascend/zh-cn/latest/tutorials/models/Qwen4-35B-A3B.html#41-docker)。

## 环境和启动参数

| 项目 | 实测 |
| --- | --- |
| 主机 | Ubuntu 24.04.4 LTS x86_64，Linux 6.8.0-31，i9-14900KF（32 逻辑 CPU），62 GiB 主机内存 |
| NPU | 1 × Ascend 910B4-1，65,536 MiB HBM，设备健康检查 OK，测试前无 NPU 进程 |
| 驱动与 CANN | HDK 26.1.1，主机 CANN 9.1.1，容器 CANN 9.3.0.P253 |
| 镜像 | `sha256:bd18973e7c9131dc6ce75437fb41178314becddecdcb71f313190c12d325ddd1` |
| Python / PyTorch / torch_npu | 3.12.13 / 2.10.0+cpu / 2.10.0.post7 |
| vLLM / vLLM Ascend | `65ada0c40e18d1100deee9c3deb351326a309e82` / `1557e5b953862b938509cefaa8bfd7b03fa17524` |
| 调度 | TP=1，EP 开启且仅一 rank，异步调度，最大 8 序列、每批最多 2,048 token，关闭前缀缓存 |
| 内存 | HBM 使用率参数 0.94，PLE 常驻 NPU，容器 `memlock=unlimited`，`pin_memory_expandable_segments:True` |
| 运行时证据 | 模型加载占 43.06 GiB，KV cache 可用 13.92 GiB，日志报告 KV cache 容量 178,468 token。QSA 使用 CANN GBSA，日志确认 LightningIndexerV2。 |

镜像拒绝指南中的 `--attention-config.enable-non-causal true`，纯文本模式由镜像自动禁用多模态前缀注意力。初次启动在 PLE 主机卸载路径申请约 19.07 GiB 锁页内存时返回 `207001`。将 PLE 放在 NPU 后可加载所有分片，但采样器小块锁页分配仍报 `207001`。单独放宽容器 memlock 和尝试 `pinned_mem_register:True` 均未消除错误。使用 `pin_memory_expandable_segments:True` 后 API 就绪。以上故障及恢复均保留日志，主机驱动和全局配置未改动。

## 测试方法

同一台主机上用镜像内 `vllm bench serve` 向 `/v1/completions` 发送流式请求。每个并发档位先做一条连通性请求和 4 条预热，再计时。固定随机种子 42，每条输入 256 token、输出 128 token，忽略 EOS。并发上限 1、4、8，客户端有空闲并发槽时立即发请求。输出吞吐按所有完成请求的输出 token 数除以该轮计时时长。TTFT 为客户端收到首 token 的延迟，TPOT 为每请求首 token 之后的平均输出 token 间隔，ITL 为逐流式 token 间隔，E2E 为整条请求耗时。资源采样每 5 秒一次。性能采集按环境检查、预热、固定负载、保存原始结果的顺序执行。参考 [CANNbot 模型推理性能采集](https://github.com/hicann/cannbot-skills/blob/master/model/model-infer-profiling/SKILL.md)。

## 服务性能

同一固定长度负载完成 112 / 112 条正式请求。下表并发指客户端配置的并发上限。

| 并发 | 成功 / 总数 | 计时 (s) | 请求/s | 输出 token/s | TTFT P50 / P95 (ms) | TPOT P50 / P95 (ms) | ITL P95 (ms) | E2E P95 (s) |
| ---| ---| --- | --- | --- | ---| --- | --- | --- | --- |
| 1 | 16 / 16 | 143.57 | 0.111 | 14.27 | 133.99 / 138.25 | 69.58 / 69.84 | 71.21 | 9.00 |
| 4 | 32 / 32 | 74.14 | 0.432 | 55.25 | 209.65 / 1,799.16 | 70.30 / 70.93 | 72.13 | 10.20 |
| 8 | 64 / 64 | 71.28 | 0.898 | 114.92 | 241.67 / 248.43 | 70.38 / 71.19 | 72.42 | 9.22 |

- 并发 8 的聚合输出吞吐约为并发 1 的 8.06 倍，TPOT P95 增加约 1.35 ms。
- 并发 4 的 32 条请求中，有 4 条 TTFT 在 1.73–1.80 s，其余请求最高约 215 ms。该档只有一轮样本，现有数据无法归因或确认长尾能稳定复现。
- 测速窗口的 68 个硬件采样点中，HBM 占用为 62,691–63,018 MiB，采样峰值约占物理 HBM 的 96.2%。AICore 瞬时采样最高 100%。
- 基准通过本机回环地址发请求，测量包含客户端、服务端和推理执行。公网访问时延和模型下载带宽不计入这些数值。

原始结果与复现文件在 [evidence](evidence/) 中。`c1.json`、`c4.json`、`c8.json` 含逐请求数据，`npu-benchmark.log` 为硬件采样，`container.sh`、`serve.sh`、`verify.sh` 和 `benchmark.sh` 记录了容器启动、服务启动、探针与压测配置。

## NPU 算子采集

使用同一配置重启服务并开启镜像内置的 Torch NPU Profiler（Level1 + PipeUtilization）。预热两次后，单独记录一条 10 输入、16 输出 token 的文本请求。以下是 `op_statistic.csv` 中累计 NPU 算子耗时前四项，比例以该采集窗口中的累计算子耗时为分母。

| 算子 | 次数 | 累计耗时 (ms) | 占比 |
| --- | ---: | ---: | ---: |
| MatMulV2 | 3,552 | 68.87 | 21.53% |
| GroupedMatmulSwigluQuantV2 | 640 | 58.14 | 18.17% |
| TextGatedResidual | 1,296 | 57.82 | 18.08% |
| GroupedMatmul | 640 | 37.05 | 11.58% |

四项合计约占 69.36%。采集还记录到 `GenericBlockSparseAttention` 和 `LightningIndexerV2` 各执行 160 次。采样只覆盖一条短请求，且 profiler 停止时仍处于 `RECORD` 状态并提示解析可能不完整。CSV 和 trace 已导出，算子占比适用于此次采集窗口。服务吞吐与延迟来自关闭 profiler 的独立测试。完整 trace、算子表和流水指标位于 [profile.tar.gz](evidence/profile.tar.gz)，传输后已核对 SHA-256。

验证容器已停止，NPU 进程清空，HBM 回落至 3,445 MiB。服务器留档目录为 `~/qwen4-a2-validation-20261210`。
