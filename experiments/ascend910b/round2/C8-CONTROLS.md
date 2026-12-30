# Round 2: W8A8 C8 controls

2026-11-18. Short diagnostic, not formal G3/G4. Single 910B4-1, frozen
v0.30 image, W8A8 checkpoint, MRV2 eager and MTP off. Each cell used eight
requests, 1024 input tokens and 32 committed output tokens. Candidates both
used 128 expert slots; the only policy difference was old prefetch vs cache
without prediction. Launches used the same explicit KV budget; actual KV
layout was not remeasured in this short window. No profiler was enabled.

| Domain | Expert cache | Original (tok/s) | Old prefetch (tok/s) | No prediction (tok/s) |
| --- | --- | ---: | ---: | ---: |
| Same | Cold | 38.10 | 13.19 | 13.40 |
| Same | Hot | 39.97 | 20.37 | 21.02 |
| Mixed | Cold | 41.39 | 11.33 | 11.81 |
| Mixed | Hot | 41.38 | 14.58 | 16.53 |

All 96 requests passed HTTP, SSE completion and token-length checks. Matched
launch settings, input hashes and benchmark source hashes were checked across
each three-way comparison. In the mixed hot cell, p95 TTFT was 0.894/5.271/5.229 s
and p95 TPOT was 177.91/432.27/369.43 ms, in the order shown above.

In that cell the old predictor scheduled 1,056 experts, with 94 useful and 962
wasted according to first-round counters; it transferred 3,339,190,272 extra
bytes (3.11 GiB). The equivalent run without prediction was 13.3% faster, but
both transferred 97,140,080,640 bytes (90.47 GiB) through 120 full-layer
fallbacks. The no-prediction counters show 25,237 unique expert requirements
across those calls (210.3 out of 256 per call on average). At unchanged bytes
per expert and no cross-call reuse, skipping unused experts alone would still
transfer about 74.3 GiB in this cell; this is an estimate, not a measured
reduction. Keep no prediction as the next ablation control; trace actual route
sets and measure H2D as independent diagnostics before choosing the next copy
strategy. This single round does not establish a formal performance benefit.

`c8-controls-audit.json` contains the validated aggregates and before/after
counter deltas. The three `c8-*-raw.tar.gz` archives retain the frozen requests,
launches and results. Task 1.2 remains partially complete: C1/C4/C16 coverage and
actual per-layer route IDs are outstanding. W4A8 and ACL graph plus MTP were not
tested in this window. `h2d_probe.py` is prepared but has not run on device.
