# Ascend Inference Lab

[English](README.en.md) · [实验索引](docs/overview.md) · [数据与绘图](benchmarks/README.md) · [复现条件](docs/reproduction.md)

研究单卡昇腾推理的两个问题：历史会话挤出显存后，恢复 KV 比重新计算快多少？专家权重放在主存时，节省显存要付出多少吞吐？核心实现包括混合注意力分块修正、缓存来源审计和配对评测。

## 长会话续问

鲲鹏 920 + 单卡 Ascend 910B4-1，Qwen3.6-35B-A3B W8A8，TP1，BF16 KV。**GM** 为 vLLM-Ascend 设备前缀缓存 + ACL Graph + 双草稿预测 MTP2，**GMS** 在同一镜像上启用 AscendStore 与 Mooncake 主存、SSD 分级缓存。设备 KV 均为 14 GiB，固定生成 1,024 token。C 表示续问并发。

**性能观察，非无损结论。** 三轮配对均提速，但首轮抽查首选 token 仅 94/96、95/96 一致。后续补丁不是这批计时结果的组成部分；64K C8 定点复查仅 3/8 条输出完全一致。[精度证据](docs/kv-offloading/accuracy.md)

| GM → GMS，三轮中位数 | 16K · 32 条历史 · C16 | 64K · 24 条历史 · C8 |
|---|---:|---:|
| 平均首 token 延迟 TTFT | 12.00 → 3.23 s（−73.12%） | 33.23 → 7.14 s（−78.50%） |
| P95 TTFT | 22.01 → 3.79 s | 59.01 → 10.10 s |
| 后续每 token 耗时 TPOT | 28.93 → 20.78 ms | 41.12 → 21.75 ms |
| 完整回答 E2E | 41.60 → 24.48 s（−41.14%） | 75.30 → 29.31 s（−61.07%） |
| **续问输出 tok/s** | **379.63 → 642.08（+69.52%）** | **105.45 → 271.79（+157.73%）** |
| 整轮 tok/s，含首问与等待 | 238.46 → 306.36（+28.57%） | 64.43 → 97.63（+51.46%） |
| 外部恢复占输入比例 | 0 → 98.44% | 0 → 93.16% |
| 整卡 HBM 峰值 GiB | 56.99 → 57.15 | 56.93 → 57.08 |
| 容器内存峰值 GiB，含文件页 | 10.74 → 29.04 | 10.93 → 48.00 |

百分比先逐轮配对，再取中位数。64K 两轮触及容器内存上限。外部恢复包含主存，不能换算成 SSD 命中率。[逐轮数据](benchmarks/results/arm.csv) · [统计方法](benchmarks/README.md)

![两档续问输出吞吐](assets/benchmarks/rate.svg)

## 为什么同样是 16K，结论相反？

12 条历史、C4 的单轮初筛中，外部恢复替代了本地命中，两侧仍各重算 3,072 token，吞吐下降 0.45%。32 条历史、C16 时，原生缓存已留不住历史，卸载才显著减少重算。**先比较重算量，再决定是否卸载。** [八档曲线和资源成本](docs/kv-offloading/README.md)

![分级恢复与解码路径](assets/architecture/kv.svg)

## 实现与验证

| 问题 | 仓库贡献与边界 |
|---|---|
| 状态恢复 | [调度补丁](experiments/ascend910b/kv-offload/mooncake/patches/arm-gms-align.diff)限定长预填充分块条件，保留验证窗口。[分块案例](docs/engineering/alignment.md) |
| SSD 加载失败 | [容量与缓冲对照](docs/engineering/storage.md)区分淘汰、批量溢出与物理读取；[审计工具](experiments/ascend910b/kv-offload/mooncake/accuracy/audit.py)核对 token 守恒。 |
| 专家分页 | [MoE](docs/moe-offloading.md)：C4 稳态解码为主机同步分页的 6.59 倍；独立 C8 整轮仍比全驻留低 61.58%。 |
| 图执行与量化 | [消融实验](docs/graph-and-mtp.md)区分图重放、预测解码和 KV 恢复；[量化与多卡](docs/quantization.md)记录未通过的组合。 |

## 离线复算

Python 3.13 与 Matplotlib 3.11.2 环境中，在仓库根目录执行：

```bash
python benchmarks/plots/render.py --check
python benchmarks/check.py
```

不需要 NPU。实机另需模型、镜像、数据和适配环境，见[复现指南](docs/reproduction.md)。RULER smoke 仅四条样本，整体 `WARN`；未提供 lite 实机结果，长期稳定性及生产可用性未验证。[后续实验](docs/roadmap.md) · [维护规则](CONTRIBUTING.md)

分级存储、图运行时与评测任务分别来自 Mooncake、vLLM-Ascend 和 RULER；专家分页参考 SGLang 社区实现。仓库记录适配、验证与实验分析，不声明上游技术所有权。详见[来源与范围](docs/overview.md)。
