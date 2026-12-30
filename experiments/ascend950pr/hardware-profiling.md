# Ascend 950 硬件性能采集规范

本说明依据 `references/cann-682/.agents/skills/model-infer-profiling/SKILL.md` 和 `model-infer-perf-breakdown` 规范整理，适用于当前 CANN 9.3.0.P257、torch-npu 2.10.0.post7、vLLM-Ascend 0.34.0rc1 环境。

## CANN profiling 路径

当前服务是 vLLM-Ascend，不是仓库内置 `executor/utils/profiler_context.py` 的轻框架，因此走外部运行时 profiling 路径。容器内已提供与 CANN 匹配的工具：

```text
/usr/local/Ascend/cann-9.3.0.P257/bin/msprof
```

不能用 `sleep` 等非 NPU 程序验证 profiling。`msprof` 会返回“Failed to find profiling data”，这是因为没有 AI 相关任务，不代表工具不可用。

## 推荐采集参数

对真实 vLLM NPU 推理进程使用以下参数组合：

```bash
msprof \
  --output=/data/profiling/<run_id> \
  --aic-metrics=Memory,PipeUtilization \
  --task-memory=on \
  --sys-profiling=on \
  --sys-interconnection-profiling=on \
  --sys-io-profiling=on \
  --hccl=on \
  --host-sys=cpu,mem,numa,cache \
  --duration=60 \
  <真实 NPU 应用或动态附着参数>
```

`--sys-interconnection-profiling=on` 用于采集 PCIe、CCU、SIO 和 UB 相关计数器；`--hccl=on` 用于多卡通信；`--aic-metrics=Memory,PipeUtilization` 和 `--task-memory=on` 用于 AI Core 访存和算子级内存信息。

## 产物验收

每次采集完成后必须检查：

- `ASCEND_PROFILER_OUTPUT/kernel_details.csv` 存在，且列数应达到 40 列以上；
- `op_statistic.csv`、`api_statistic.csv`、`operator_details.csv`、`step_trace_time.csv` 存在；
- `trace_view.json` 是完整 JSON，文件末尾为 `]`；
- 多卡场景存在通信摘要或 `communication*.json`；
- 采集目录位于本地可写文件系统，不能直接假设 `/data` 或网络挂载能够被 CANN 离线解析器正常处理。

## 非 profiling 兜底指标

- SSD：使用独立目录的 `dd` direct I/O，并同时采集 `/proc/diskstats`；不对模型目录或块设备裸写；
- DDR：保留 `numactl -H`、`numastat -m` 和 `/proc/meminfo`。没有 STREAM 或同类工具时，不把内存占用量报告为内存带宽；
- PCIe：保留 `lspci -vv` 的链路宽度和速率。只有 `msprof` 计数器或专用链路基准成功时，才报告实际吞吐；
- HBM：只有 `msprof` Memory 计数器或厂商带宽工具产出时才报告 HBM 带宽；`npu-smi` 的 HBM 占用和 NPU 利用率不能替代带宽。

## 当前现场结论

- `msprof`：容器内可用，版本与 CANN 9.3.0.P257 匹配；
- `fio`：不可用，不能作为当前现场的必选依赖；
- `iotop`：不可用，`msprof --host-sys` 的 disk 类型不能开启；
- `npu-smi`、`hccn_tool`、`lspci`、`numactl`、`numastat`、`perf`、`dd`：可用；
- 当前没有必要下载外部 profiling 包。下载不同 CANN 版本的 `msprof` 反而会引入工具与驱动不匹配风险。
