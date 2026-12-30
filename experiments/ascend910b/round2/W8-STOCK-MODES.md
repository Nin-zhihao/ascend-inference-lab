# W8 全驻留原版的 ACL Graph 和 MTP 筛选

第 244 次窗口用冻结的 W8A8 checkpoint 和固定 vLLM-Ascend v0.30.0 镜像，
在 910B / arch22 上运行 TP1、MRV2，无前缀缓存和固定 8 GiB KV。上限为
16 条序列和每批 4,096 token。六档分别先热身，用同批 1,024/32 混合领域短
输入测 C4/C8/C16。每格样本数等于并发，吞吐是提交的输出 token/s，延迟为 ms。

W4/W8 两份 checkpoint 都有 40 层目标模型和 1 层 MTP。索引、量化描述与
safetensors header 交叉核对：每份均含 785 个 MTP 张量，都是 BF16/`FLOAT`；
768 个来自 256 个专家的三份矩阵，其余 17 个是其它 MTP 权重。两份配置都
使用共享 embedding。见 `audit_stock_mtp_inventory.py` 与 `stock-mtp-inventory.jsonl`。
这里的 MTP2 是复用同一层执行两步 draft，MTP1 执行一步。

| 原版模式 | C4 吞吐 | C8 吞吐 | C16 吞吐 | C8 P95 TTFT / TPOT / E2E | 图池 GiB | 结果 |
|---|---:|---:|---:|---|---:|---|
| Eager，MTP 关闭 | 20.81 | 40.60 | 75.90 | 890.1 / 181.9 / 6301.5 | — | PASS |
| Eager，MTP1 | 28.41 | 53.73 | 102.93 | 968.0 / 120.4 / 4695.1 | — | PASS |
| Eager，MTP2 | 34.73 | 67.28 | 115.91 | 1018.4 / 102.3 / 3802.6 | — | PASS |
| ACL Graph，MTP 关闭 | 127.53 | 183.48 | 261.24 | 776.4 / 24.5 / 1389.8 | 0.44 | PASS |
| ACL Graph，MTP1 | 124.67 | 186.53 | 247.75 | 819.3 / 23.0 / 1369.4 | 0.45 | PASS |
| ACL Graph，MTP2 | 140.74 | 190.50 | 248.51 | 842.4 / 21.7 / 1336.2 | 0.48 | PASS |

本次短档计入 168 个成功请求。

| 原版模式 | C4/C8/C16 精确目标形状 FULL 回放 | C4/C8/C16 draft 接受 / 提议 token |
|---|---|---|
| Eager，MTP 关闭 | 0 / 0 / 0 | 0/0、0/0、0/0 |
| Eager，MTP1 | 0 / 0 / 0 | 51/74、106/147、216/288 |
| Eager，MTP2 | 0 / 0 / 0 | 73/110、144/226、281/450 |
| ACL Graph，MTP 关闭 | 30 / 29 / 27 | 0/0、0/0、0/0 |
| ACL Graph，MTP1 | 17 / 16 / 14 | 53/72、106/145、217/285 |
| ACL Graph，MTP2 | 12 / 13 / 11 | 72/108、137/236、276/460 |

图 + MTP2 保留为联合档目标。C16 的图 + MTP 关闭另作高吞吐对照。
这里是三档短测，实际图回退与 draft prefill/decode 形状均见审计 JSON。
MTP2 的完整 `n=1..16` 原版短形状探针另见 `GRAPH-MTP.md`，不能替代候选
覆盖或正式吞吐。W4 的同协议结果见 `W4-STOCK-MODES.md`。

原始窗口证据 `w8-stock-modes-244-raw.tar.gz`，独立复算
`w8-stock-modes-244-audit.json`，生产核验 `production-restored-w8-244.json`。
