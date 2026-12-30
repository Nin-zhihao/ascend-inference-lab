# W8A8 exact demand A/B — 2026-11-18

Compared `demand` (candidate 215) to `full` (216) in the same 910B4-1 window.
Both ran the same engine sources, 128 LRU slots per layer, no lookahead,
arch2201 TP1/MRV2 eager, no MTP, and 8 GiB fixed KV planning budget. Same
checkpoint, input hash, benchmark hash and launch flags except fallback mode.
Each cell used 8 requests, C8, 1024 input and 32 output tokens, with no
route/precision/profiler instrumentation running during the timings. 64/64
requests succeeded across both sides. `audit_demand.py` recomputes summaries
from the raw SSE events and confirms worker counter conservation.

| C8 cell | Output token/s, full → demand | P95 TTFT (s) | P95 TPOT (ms) | Fallback H2D GiB |
|---|---:|---:|---:|---:|
| Same cold | 13.28 → 13.44 | 6.52 → 6.41 | 482 → 476 | 90.47 → 72.05 |
| Same hot | 20.69 → 20.66 | 5.10 → 4.97 | 270 → 274 | 90.47 → 71.87 |
| Mixed cold | 11.50 → 11.76 | 6.88 → 6.76 | 588 → 574 | 90.47 → 74.28 |
| Mixed hot | 15.73 → 16.39 | 5.19 → 5.08 | 395 → 377 | 90.47 → 73.73 |

Mixed-hot fallback traffic drops 18.5%, with +4.2% observed short throughput
relative to the matched whole-pool candidate. The earlier original full
resident 35B reference was 41.38 tokens/s for this short cell. The experiment
does not meet a performance acceptance gate and does not establish a capacity
improvement. Both 128-slot candidates retain the same 809,500,672-byte
full-index pool; sparse writes do not reduce its allocated HBM.

The mixed-hot fallback made 840 synchronous copy calls in `full`, 31,472 in
`demand`. The seven fields consist of two large matrices (2 MiB and 1 MiB
per expert) and five small scale/offset fields (16 KiB combined per expert).
Next compare coalescing the small fields and bounded async staging of weight
ranges, keeping the original full-copy control. No new prefetch, no D2D and
no dynamic flag relaxation are needed to test that hypothesis.

The working tree adds the opt-in `demand_small_coalesced` mode: load only
the missing matrix rows, but load the five small fields in full once per
pool owner. The separate
`c8-copy-submission-model.json` uses the traced C8 mixed-hot rerun: it
predicts 30,814 → 9,404 fallback calls with 86 MiB extra H2D. Bridging one
missing matrix row would bring the estimate to 2,638 calls but add about
10 GiB; keep matrix selection exact for the first comparison.

`demand-layer-probe.json` is a separate 8-step, one-request teacher-prefix
comparison. All 320 observed layer/step arrays and all 8 logit vectors were
finite and exactly equal (max_abs 0; top1 8/8). The independent C8 free-run
texts matched for 19/32 prompts between the two variants. An identical
`demand` rerun (213 vs 215) matched 13/32 under the same protocol, so the
C8 text counts are not a deterministic precision comparison. Fix scheduler
batch shape and teacher tokens for further C8 precision; do not substitute
either diagnostic for G0/G1.

Code behavior: synchronous copies publish residency only after all fields
complete; layer changes/resets invalidate the shared pool. Native logical
IDs, group layout and one combine are preserved. `full` is the default and
an explicit rollback. Runtime copy errors propagate with invalid residency.
ROUTE-REPLAY.md records mixed and over-slot demand (including phase counts).
Undersubscribed decode-only over-slot and graph/MTP combinations are not
claimed by the W8A8 eager run.

Raw artifacts: `demand-213-raw.tar.gz`, `demand-215-raw.tar.gz`,
`demand-216-raw.tar.gz`, and `demand-pair-audit.json`. Full tensor captures
remain under `evidence/e3-logits-round2-{215,216}` on the test server.

## Same-window coalescing screen (217/218)

Both opt-in candidates used the same new engine/observer files and the
same C8 1024/32 short harness. The observer exports separate demand and
speculative H2D/D2D counters; candidate reads from both modes reconcile
demand H2D against slot plus fallback movement, with zero speculative
copies and zero D2D. CPU fixture coverage for speculative on-time, late,
wrong and cancel counters is separate from this no-lookahead device test.

| C8 cell | Output token/s, exact → coalesced | Fallback copy calls | Fallback H2D GiB |
|---|---:|---:|---:|
| Same cold | 13.60 → 13.65 | 34,125 → 10,462 | 72.03 → 71.83 |
| Same hot | 21.16 → 21.49 | 34,027 → 10,350 | 71.98 → 72.04 |
| Mixed cold | 11.80 → 12.01 | 30,569 → 9,416 | 74.42 → 74.31 |
| Mixed hot | 16.72 → 16.79 | 30,590 → 9,358 | 74.40 → 74.44 |

In mixed hot this was 69.4% fewer fallback calls, +0.4% short throughput,
P95 TTFT 5.101 → 4.852 s and P95 TPOT 364.8 → 370.7 ms. This is a real
submission reduction, with almost unchanged useful traffic, but no clear
throughput win. All 64 requests succeeded. In the separate fixed-prefix
probe, 320/320 layer outputs and 8/8 logits were exactly equal. C8 free
texts are not a fidelity gate; observed scheduler grouping can vary.

Retain the mode for diagnosis, with the default still `full`. To advance
3.3/3.5, use actual layer phase timelines to test bounded staging/events
and whether ready/cold work can overlap the large remaining matrix copies.
The implementation here is still synchronous and does not close those tasks.
Archives: `demand-coalesced-217-218-raw.tar.gz`, `coalesced-audit.json`,
`coalesced-layer-probe.json`.
