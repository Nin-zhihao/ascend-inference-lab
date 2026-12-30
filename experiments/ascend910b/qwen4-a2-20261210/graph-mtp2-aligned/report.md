# Qwen4 W4A8 单卡 Graph + MTP2 AISBench 对齐评测

通过 29/30 格，850 条位于完全通过的测试格。30 格共完成 930 条正式请求，全部逐条核对输入长度与 1,024 输出 token。

32K × 并发 16 预检完成 16/16 条，最大实测 FULL 图为 33 token。统一配置报告 KV 容量 379,019 token。16 条请求仅输入合计 524,288 token，长输入会形成排队，实际回放尺寸见逐格数据。

运行于单卡 Ascend 910B4-1，使用固定镜像与本机 W4A8 权重、TP1、FULL_DECODE_ONLY、MTP2。服务端图捕捉接收请求数，目标模型每请求验证宽度为 3 token。每格验收检查目标尺寸覆盖及最大并发尺寸的 FULL 回放。

同机回环流式 completions，temperature=0，seed=42，ignore_eos=true。各格一条独立的同长度预热，正式请求数为并发的五倍。提示来自本机软件文档，按 Qwen4 tokenizer 校准。Qwen3.6 对照口径来自用户提供的参数。数据集哈希已留档。小样本 P95/P99 为观测分位。

| 输入 token | 客户端并发 | 验收 | 最大 FULL 图 token | 输出 token/s | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | MTP 接受率 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 通过 | 3 | 92.95 | 147.14 | 12.11 | 12534.39 | 64.91% |
| 1024 | 2 | 通过 | 6 | 162.25 | 247.04 | 13.56 | 14056.68 | 62.79% |
| 1024 | 4 | 通过 | 12 | 269.31 | 481.21 | 15.68 | 16287.46 | 62.18% |
| 1024 | 8 | 通过 | 24 | 451.85 | 851.67 | 19.04 | 19897.56 | 62.32% |
| 1024 | 16 | 通过 | 48 | 726.16 | 1339.62 | 24.50 | 25426.18 | 61.66% |
| 2048 | 1 | 通过 | 3 | 94.57 | 228.67 | 11.97 | 12443.33 | 68.97% |
| 2048 | 2 | 通过 | 6 | 165.92 | 379.96 | 13.16 | 13813.20 | 68.65% |
| 2048 | 4 | 通过 | 12 | 276.58 | 841.64 | 16.02 | 16671.45 | 66.03% |
| 2048 | 8 | 通过 | 24 | 445.86 | 1437.66 | 19.90 | 20705.58 | 69.46% |
| 2048 | 16 | 通过 | 48 | 689.11 | 2610.16 | 26.33 | 27739.80 | 66.74% |
| 4096 | 1 | 通过 | 3 | 88.02 | 381.90 | 12.41 | 13074.65 | 62.92% |
| 4096 | 2 | 通过 | 6 | 148.53 | 696.85 | 14.17 | 15154.46 | 60.52% |
| 4096 | 4 | 通过 | 12 | 259.56 | 1613.34 | 16.79 | 18186.80 | 65.54% |
| 4096 | 8 | 通过 | 24 | 402.72 | 2864.80 | 22.09 | 23149.18 | 65.16% |
| 4096 | 16 | 通过 | 48 | 588.59 | 5317.66 | 30.00 | 33569.26 | 63.64% |
| 8192 | 1 | 通过 | 3 | 92.36 | 765.20 | 10.59 | 11598.90 | 74.00% |
| 8192 | 2 | 通过 | 6 | 145.63 | 1341.33 | 14.12 | 15349.13 | 66.29% |
| 8192 | 4 | 通过 | 12 | 231.66 | 2904.22 | 19.24 | 20611.72 | 64.49% |
| 8192 | 8 | 通过 | 24 | 342.65 | 5380.94 | 24.97 | 28311.87 | 64.26% |
| 8192 | 16 | 通过 | 48 | 483.37 | 10415.68 | 39.24 | 42369.09 | 64.75% |
| 16384 | 1 | 通过 | 3 | 82.63 | 1569.71 | 10.91 | 12711.13 | 68.58% |
| 16384 | 2 | 通过 | 6 | 126.11 | 2994.73 | 15.10 | 17861.62 | 63.80% |
| 16384 | 4 | 通过 | 12 | 187.74 | 5542.10 | 21.65 | 24932.93 | 62.72% |
| 16384 | 8 | 通过 | 24 | 268.35 | 10666.21 | 35.50 | 38647.68 | 63.17% |
| 16384 | 16 | 通过 | 48 | 345.91 | 21064.87 | 52.72 | 66547.78 | 63.60% |
| 32768 | 1 | 通过 | 3 | 64.57 | 3289.50 | 12.65 | 16217.60 | 52.69% |
| 32768 | 2 | 通过 | 6 | 103.55 | 5538.56 | 18.77 | 24389.66 | 62.42% |
| 32768 | 4 | 通过 | 12 | 141.43 | 11063.61 | 28.60 | 36621.21 | 63.86% |
| 32768 | 8 | 通过 | 24 | 185.09 | 21766.67 | 54.97 | 59909.48 | 66.65% |
| 32768 | 16 | 已完成请求，图回放验收未通过 | 33 | 201.16 | 56973.68 | 67.11 | 112646.92 | 66.83% |

## 图捕捉与回放核对

1024 × 1: target captures=[3]; formal maximum-graph replay=True; observed FULL sizes=[3]
1024 × 2: target captures=[3, 6]; formal maximum-graph replay=True; observed FULL sizes=[3, 6]
1024 × 4: target captures=[3, 6, 9, 12]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12]
1024 × 8: target captures=[3, 6, 9, 12, 15, 18, 21, 24]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12, 15, 18, 21, 24]
1024 × 16: target captures=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]; formal maximum-graph replay=True; observed FULL sizes=[3, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]
2048 × 1: target captures=[3]; formal maximum-graph replay=True; observed FULL sizes=[3]
2048 × 2: target captures=[3, 6]; formal maximum-graph replay=True; observed FULL sizes=[3, 6]
2048 × 4: target captures=[3, 6, 9, 12]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12]
2048 × 8: target captures=[3, 6, 9, 12, 15, 18, 21, 24]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12, 15, 18, 21, 24]
2048 × 16: target captures=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]
4096 × 1: target captures=[3]; formal maximum-graph replay=True; observed FULL sizes=[3]
4096 × 2: target captures=[3, 6]; formal maximum-graph replay=True; observed FULL sizes=[3, 6]
4096 × 4: target captures=[3, 6, 9, 12]; formal maximum-graph replay=True; observed FULL sizes=[3, 9, 12]
4096 × 8: target captures=[3, 6, 9, 12, 15, 18, 21, 24]; formal maximum-graph replay=True; observed FULL sizes=[3, 9, 12, 15, 18, 21, 24]
4096 × 16: target captures=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]; formal maximum-graph replay=True; observed FULL sizes=[3, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]
8192 × 1: target captures=[3]; formal maximum-graph replay=True; observed FULL sizes=[3]
8192 × 2: target captures=[3, 6]; formal maximum-graph replay=True; observed FULL sizes=[3, 6]
8192 × 4: target captures=[3, 6, 9, 12]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12]
8192 × 8: target captures=[3, 6, 9, 12, 15, 18, 21, 24]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12, 15, 18, 21, 24]
8192 × 16: target captures=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]; formal maximum-graph replay=True; observed FULL sizes=[3, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]
16384 × 1: target captures=[3]; formal maximum-graph replay=True; observed FULL sizes=[3]
16384 × 2: target captures=[3, 6]; formal maximum-graph replay=True; observed FULL sizes=[3, 6]
16384 × 4: target captures=[3, 6, 9, 12]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12]
16384 × 8: target captures=[3, 6, 9, 12, 15, 18, 21, 24]; formal maximum-graph replay=True; observed FULL sizes=[3, 18, 21, 24]
16384 × 16: target captures=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]; formal maximum-graph replay=True; observed FULL sizes=[3, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]
32768 × 1: target captures=[3]; formal maximum-graph replay=True; observed FULL sizes=[3]
32768 × 2: target captures=[3, 6]; formal maximum-graph replay=True; observed FULL sizes=[3, 6]
32768 × 4: target captures=[3, 6, 9, 12]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12]
32768 × 8: target captures=[3, 6, 9, 12, 15, 18, 21, 24]; formal maximum-graph replay=True; observed FULL sizes=[3, 6, 9, 12, 15, 18, 21, 24]
32768 × 16: target captures=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]; formal maximum-graph replay=False; observed FULL sizes=[3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33]

客户端并发表示同时发出的请求数。实际 Decode 批次受分块 prefill、调度及 KV 容量影响。捕捉范围覆盖配置请求尺寸，但正式批次未必达到并发上限。

[覆盖表](coverage.csv) · [逐格明细](summary.csv) · [图回放审计](runtime-audit.json) · [AISBench 原始归档](evidence.tar.gz)

## 独立诊断

另采集了 1K 和 128K 输入的 profiler trace，每条输出 128 token。128K 使用单序列、135,168 token 上下文的独立服务，超出本次正式矩阵。

[Profiler 原始归档](profile.tar.gz)
