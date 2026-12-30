# 910B W8 联合优化性能实验

同一张 910B4-1 串行运行 Qwen3.6-35B-A3B ModelSlim W8A8。SGLang 每轮使用同一批混合领域输入，固定采样参数和输出长度。每组共测 30 个长负载格和 3 个短格，运行 3 轮。vLLM-Ascend 0.23 的 Graph 和 Graph + MTP2 另测三轮短格。全表共 414 个计时格、27,420 条计时请求。

| 组别 | 测试内容 |
|---|---|
| B0 | 全驻留 SGLang Decode Graph，作为原生基线 |
| P | 社区分页复现，6,400 槽，设备侧决策、重映射、六字段 gather 和 Prefill 页表发布 |
| PR | 在 P 上增加跨 Prefill wave 复用、小批 Prefill 批量 gather，以及 Decode 图内六字段融合 gather |
| H1 | Prefill 沿用 PR，Decode 使用同一页表，未驻留专家交给同源 CPU INT8/VNNI，驻留专家留在 NPU。8 行尝试热专家子图，其他形状走紧凑热投影，两侧结果按原 Top-K 顺序统一合并 |
| V-G / V-M | vLLM-Ascend 0.23 Graph 和 Graph + MTP2。记录实际图桶、请求并发及 draft 计数 |

短格为 `1024→128`，并发 4、8、16。正式格为 `1024/2048/4096/8192/16384/32768→1024`，并发 1、2、4、8、16。各组固定 `16384` Prefill 分块、TP1、48 GiB 无 swap 容器限制。SGLang 请求相同的 517,376-token KV，结果以日志中的实际分配和 GDN 槽为准。正式格按短格、8K/16K 主格、其余格的顺序采样。计时前独立预热，完整输出用提交 token ID 计数。输出序列哈希用于描述差异，吞吐和序列一致性均不决定后续是否继续测量。

在实验目录的父目录运行。它必须已有冻结脚本、镜像、模型和槽表。容器使用 `org.strata.experiment=combined-w8`，日志和镜像指纹保存在每次尝试目录，退出时只停止该次实验容器。

```bash
bash combined/build_images.sh
PYTHONPATH=$PWD python3 combined/run_matrix.py combined-perf-20261215 --dry-run
PYTHONPATH=$PWD python3 combined/run_matrix.py combined-perf-smoke --smoke
PYTHONPATH=$PWD python3 -u combined/run_matrix.py combined-perf-20261215
python3 combined/report_matrix.py combined-perf-20261215
```

同一个输出路径可续跑，已采齐请求和显存的格子会跳过。中途重启后，历史尝试目录仍可复核。`progress.json` 即时保存原始格状态和各组的中位数。`report.csv` 保留完整矩阵，以及当前尚无数据的格子。在正式队列外可以只读生成快照。仅在实际 KV/GDN 一致时用 HBM 差额解释专家卸载效果。当前使用整卡 HBM 样本减去实验前空闲占用和启动日志里公布的 KV/GDN 大小，后者有日志舍入误差。计时不读取每步设备页表，表内只保留服务日志能观察到的次数和抽样字节。全层逐步换入、输出首次分歧和异构计算重叠需要独立诊断。

实机路径为 `/home/labuser/workspace/strata-w8-55217/combined-perf-20261215`。`combined-perf-smoke` 中的输出长度是 16，仅用于核实设备路径和采集程序。

项目记录见 [社区分页复现](../../../../../docs/910B-W8专家分页社区复现-2026-12-12.md)、[12 月 15 日评估](../../../../../专家卸载问题评估-1215.md)和[工作区规范](../../../../../AGENTS.md)。


