# W4 routed dispatch and fallback timing — attempts 234 and 236

Attempt 234 stopped before the paired trace because a diagnostic directory
name collided with an earlier attempt. It did not overwrite evidence, and
the production recovery record is in its raw archive. Attempt IDs are now
part of the probe directory names and checked before the device window.

Attempt 236 matched the fixed prefix across 8 steps and 40 layers. Ordered
logical ID and router-weight fingerprints agreed for all 320 calls. Each
call used one native fused experts dispatch. The candidate's route checks
covered 280 slot calls (physical slots translated back via current owners)
and 40 fallback calls (identity mapping with valid rows). In the isolated
NPU fixture, the first H2D succeeded before an injected failure. Neither
the overwritten slot owner nor the fallback valid set was published; the
subsequent retry was byte-exact for all six packed fields. These checks
cover the targeted 3.4 G0 diagnostic; they do not replace the large formal
6.1 text/image suite or MTP rollback verification.

Evidence: `w4-g0-234-raw.tar.gz`, `w4-g0-236-raw.tar.gz`,
`w4-g0-236-audit.json` and `production-restored-w4-236.json`. The 236
same-prefix computation also matched all 320 layer outputs and 8 logit
vectors exactly. It verified the same KV allocation and balanced demand
H2D accounting; the uninstrumented C8 mixed diagnostic was
37.51 tok/s stock vs 18.01 tok/s offload.

The separate instrumented C8 mixed-domain 1024/32 workload (8 successful
requests) reports nested host elapsed scopes, not DMA overlap:

| Host scope | Calls | Sum |
|---|---:|---:|
| Prefill and mixed | 120 | 2,492.7 ms |
| Fallback copy within prefill/mixed | 120 | 2,077.3 ms |
| Decode | 1,240 | 6,454.3 ms |
| Host slot stage within decode | 1,240 | 3,735.9 ms |
| Slot H2D within the slot stage | 3,279 | 3,592.1 ms |
| Native MoE across phases | 1,360 | 2,263.9 ms |
| Compute boundary wait across phases | 1,360 | 214.2 ms |

This triggers task 3.5: fallback copy accounts for much of prefill/mixed
MoE. Decode also needs a separate slot-path optimization; improving only
the prefill fallback is unlikely to erase its throughput deficit.
Use native AllGather dispatch once, derive ready/cold partitions from
its expert-ordered groups and current layer slots, scatter both MLP
outputs to original expanded-row positions, then call native combine
once. The CPU partition proof (`ready_cold_plan.py`) covers order,
empty groups, repeated routed rows and physical slot order differing
from logical expert order. With a 4,096-token prefill, top-8, H2048 and
BF16 output, one full expanded output can use 128 MiB. A second full-size
temporary or another packed-weight bank must be charged to peak memory.
The follow-up `W4-READY-COLD.md` records the single-layer native GMM and
combine test, including 4,096-token prefill. Split plus pinned overlap
ran slower than exact synchronous demand. The split synchronous path
gave a small long-prefill gain with higher peak allocation and worse
short-mixed latency. Keep exact synchronous demand for slot screening.
The formal whole-model G0/G1 suite remains open.

For task 4.3, `w4-slot-budget-233.json` projects readiness differences
from the one 96-slot allocator sample and measured field sizes. With all
non-slot allocation held constant, the projected savings GiB at
64/96/112/128/192 are 11.25/9.33/8.37/7.41/3.57. This is an ordering for the
slot screen. It is not a workload-peak comparison or candidate freeze.
