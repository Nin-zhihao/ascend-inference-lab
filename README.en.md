# Ascend Inference Lab

[中文](README.md) · [Evidence index](docs/overview.md) · [Data and plots](benchmarks/README.md) · [Requirements](docs/reproduction.md)

When is restoring conversation history cheaper than recomputing it on a single Ascend NPU? How much throughput does expert paging trade for device memory? This repository contains a hybrid-attention scheduling patch, cache-source audits and paired inference experiments.

## Follow-up performance

Kunpeng 920, one Ascend 910B4-1, Qwen3.6-35B-A3B W8A8, TP1, BF16 KV. **GM** uses vLLM-Ascend device prefix caching, ACL Graph and two speculative tokens (MTP2). **GMS** adds AscendStore and Mooncake DRAM/SSD tiers to the same image. Both reserve 14 GiB of device KV and generate 1,024 tokens per follow-up. C denotes follow-up concurrency.

**The new evaluation found no task accuracy regression on the samples tested.** The frozen baseline, live recomputation and cache restore each scored 100 on the four RULER v2 smoke samples. The separate three-run performance comparison below predates the chunk alignment patch. [Method and scope](docs/kv-offloading/accuracy.md)

| GM → GMS, three-run medians | 16K · 32 histories · C16 | 64K · 24 histories · C8 |
|---|---:|---:|
| Mean time to first token (TTFT) | 12.00 → 3.23 s (−73.12%) | 33.23 → 7.14 s (−78.50%) |
| P95 TTFT | 22.01 → 3.79 s | 59.01 → 10.10 s |
| Time per subsequent token (TPOT) | 28.93 → 20.78 ms | 41.12 → 21.75 ms |
| End-to-end latency (E2E) | 41.60 → 24.48 s (−41.14%) | 75.30 → 29.31 s (−61.07%) |
| **Follow-up output tok/s** | **379.63 → 642.08 (+69.52%)** | **105.45 → 271.79 (+157.73%)** |
| Full cycle tok/s, including first turn and wait | 238.46 → 306.36 (+28.57%) | 64.43 → 97.63 (+51.46%) |
| External input share | 0 → 98.44% | 0 → 93.16% |
| Peak board HBM, GiB | 56.99 → 57.15 | 56.93 → 57.08 |
| Peak container RAM including file cache, GiB | 10.74 → 29.04 | 10.93 → 48.00 |

Percentages are medians of paired changes. Two 64K runs reached the memory limit. External loads include DRAM and do not measure SSD hit rate. [Runs](benchmarks/results/arm.csv) · [Method](benchmarks/README.md)

![Follow-up throughput](assets/benchmarks/rate.svg)

## Why did two 16K workloads disagree?

At C4 with 12 histories, external hits replaced local hits. Both paths recomputed 3,072 tokens and throughput fell 0.45% in a single run. At C16 with 32 histories, offloading avoided substantial recomputation. Compare actual recomputation before choosing a tier. [Length sweep and costs](docs/kv-offloading/README.md)

![Tiered cache lookup and decode](assets/architecture/kv.svg)

## Implementation and validation

- [Scheduling patch](experiments/ascend910b/kv-offload/mooncake/patches/arm-gms-align.diff): align long prefill chunks without splitting verifier windows. [Case study](docs/engineering/alignment.md)
- [SSD case study](docs/engineering/storage.md): separate eviction, buffer overflow and physical reads. [Token accounting](experiments/ascend910b/kv-offload/mooncake/accuracy/audit.py)
- [MoE](docs/moe-offloading.md): C4 steady decode reached 6.59 times host-synchronous paging. In a separate C8 test, full-cycle throughput was 61.58% below full residency.
- [Graph and MTP ablations](docs/graph-and-mtp.md) and [quantization and multi-card limitations](docs/quantization.md).

## Offline verification

From the repository root with Python 3.13 and Matplotlib 3.11.2:

```bash
python benchmarks/plots/render.py --check
python benchmarks/check.py
```

No NPU required. Live runs require separate weights, images and datasets; see [reproduction](docs/reproduction.md).

## Validation scope

Early top-1 agreement was 94/96 and 95/96. In a separate patched 64K C8 check, 3/8 sequences matched exactly and 8/8 retrieval answers were correct. Manual review found similar wording after decoding the differing sequences. The new framework reports task scores separately from token agreement. The smoke verdict was `WARN` because some outputs reached their token budget. No live lite results are included. Long-term stability and production readiness remain unverified. [Roadmap](docs/roadmap.md) · [Maintenance](CONTRIBUTING.md)

Mooncake supplies storage, vLLM-Ascend the runtime, and RULER the tasks. Expert paging follows SGLang community work. This repository focuses on adaptation, measurement and validation. [Attribution](docs/overview.md)
