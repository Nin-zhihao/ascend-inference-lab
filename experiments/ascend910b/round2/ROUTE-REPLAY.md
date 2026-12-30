# Routed expert demand and policy screen — 2026-11-18

`demand-215-raw.tar.gz` contains the 16 diagnostic routes and request logs:
C1/C4/C8/C16 × same/mixed domain × cold/hot, 1024 input tokens and 8 output
tokens. There were 116 successful requests and 6,240 layer-step rows, all
complete 40-layer passes. Separate C8 1024/32 uninstrumented results for
B0, old lookahead and cache only are in `C8-CONTROLS.md`. Do not mix those
timings with traced runs or extrapolate the short traces to formal inputs.

| Phase | Layer steps | Unique expert demand (sum over layer steps) | Full-index pool steps |
|---|---:|---:|---:|
| Prefill | 640 | 126,768 | 640 |
| Mixed | 1,120 | 236,934 | 1,120 |
| Decode | 4,480 | 86,521 | 0 |

Each row records logical expert IDs, multiplicities, layer, physical bytes
and the runtime's actual fallback branch. Expert count is 256 and all
packed fields total 3,162,112 bytes per expert. In eager non-MTP decode,
16 requests × 8 routes cannot demand more than 128 experts in one step;
the observed lack of decode fallback does not cover MTP or higher batches.
The mixed C8 hot trace repeats an estimated 74.18 GiB of fallback bytes
already transferred earlier in that cold/hot pair. That is distinct from
repeated token routes within one layer-step, which are deduplicated before
transfer. Historical speculative traffic is reconciled separately from old
prefetch worker counters in `c8-controls-audit.json`: the mixed-hot case had
1,056 predictions (94 useful, 962 wasted), roughly 3.11 GiB H2D. The new
route traces run without speculative traffic.

The frozen comparison uses the same-domain cold trace to train fixed-hot
and the different mixed-domain cold trace to evaluate. Formal validation
inputs were not used to choose a policy. The replay protects the complete
current batch, treats each layer's slots independently, and models fallback
as shared across layers without D2D reads from slots. A hot audit seeds the
preceding cold trace. To reconstruct demand, `audit_demand.py` runs
`replay_routes.py` with the captured expert sets. LRU ties in the replay use
logical ID rather than slot order, so tiny differences do not qualify a
policy. The Belady number applies only to cacheable batches.

Total estimated demand H2D GiB, mixed-domain cold:

| Workload / slots | LRU | LFU-decay | Fixed-hot | Belady |
|---|---:|---:|---:|---:|
| C8 / 64 | 81.86 | 81.90 | 81.87 | 81.77 |
| C8 / 128 or 192 | 81.77 | 81.77 | 81.77 | 81.77 |
| C16 / 64 | 137.70 | 137.70 | 137.73 | 137.18 |
| C16 / 128 or 192 | 135.76 | 135.76 | 135.76 | 135.76 |

Retain LRU for the next hardware screen. Neither deployable replacement
beats it meaningfully, and even the C16/64 oracle advantage is only ~0.52
GiB. Keep 64 and 128 as the primary measurement pair. Adding 64 slots per
layer costs ~7.54 GiB in physical weight buffers; 192 shows no traffic benefit
over 128 here, but the separate 4.3 hardware/capacity screen remains open.
Results and all C1/C4 entries are in `route-audit.json`.
