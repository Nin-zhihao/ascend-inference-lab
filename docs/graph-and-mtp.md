# ACL Graph 与 MTP：先固定基线

图重放减少逐步提交开销；多 token 预测（MTP）以额外草稿计算换取一次验证推进多个位置。草稿接受率、批形状和输出长度决定两者是否互补。图捕获只表示形状已准备，运行时重放记录才说明实际使用。

## 全驻留短答

[W4A8 筛选](../experiments/ascend910b/round2/W4-STOCK-MODES.md)：910B 单卡，Qwen3.6-35B-A3B，vLLM-Ascend 0.30.0、TP1、KV 8 GiB，关闭前缀缓存，无历史。各档热身后单轮，输入 1,024、输出 32，每格请求数等于并发。单位为整体输出 tok/s。请求完成不代表精度等价。

| 执行方式 | C4 | C8 | C16 |
|---|---:|---:|---:|
| Eager | 20.34 | 40.13 | 71.72 |
| Eager + MTP2 | 35.12 | 60.83 | 102.66 |
| ACL Graph | 115.83 | 185.61 | 259.72 |
| ACL Graph + MTP1 | 127.95 | 179.13 | 244.35 |
| ACL Graph + MTP2 | 125.88 | 185.48 | 244.25 |

C4 图加 MTP1 最高，C16 单独开图反而更高。不能从 Eager 的收益推断图模式下也能等比例叠加。[启动参数](../experiments/ascend910b/round2/run_w4_stock_modes_remote.py) · [运行审计](../experiments/ascend910b/round2/audit_w4_stock_modes.py)

## 联合长答

[x86 单轮](910B-ACLGraph-MTP2-KV联合实测.md)：910B4-1、Qwen3.6 W8A8、vLLM-Ascend，12 条历史、C4、8,576 → 1,024，检索通过，未证明数值等价。GM 加卸载，续问 256.52 → 258.04 tok/s（约 +0.6%）；首字省 251 ms，但另 1,023 个间隔各增加约 0.265 ms，平均完成时间并未缩短。已有图与卸载再加 MTP2，整轮 153.45 → 189.88 tok/s（约 +23.7%），显存增加约 2.63 GiB。两个增量的分母不同。

独立 [Qwen4 W4A8 形状验证](../experiments/ascend910b/qwen4-a2-20261210/graph-mtp2-aligned/report.md) 中，30 格仅 29 格通过。32K C16 请求虽完成，目标验证宽度为 3 × 16，最大实测 FULL 图仅 33，不能把客户端并发视为实际重放尺寸。
