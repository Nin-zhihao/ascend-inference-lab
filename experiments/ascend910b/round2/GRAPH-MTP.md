# Original W8 ACL Graph / MTP2 diagnostic

The unchanged vLLM-Ascend v0.30.0 35B W8A8 engine on 910B accepted
`FULL_DECODE_ONLY`, MTP depth 2, TP1 and MRV2. It instantiated
`NPUModelRunner` with `AscendMTPSpeculator`. In attempt 221, the collected
worker descriptors (`b0-graph-mtp2-221-raw.tar.gz`) show:

| Stage | Configuration was `[3,6,…,48]` | Effective FULL capture |
|---|---|---|
| Target verify | `(K+1)*n`, uniform width 3 | All `n=1..16` |
| Draft initial step | Uniform width 3 | All `n=1..16` on this descriptor path; ordinary prefill need not match |
| Draft autoregressive decode | Uniform width 1 | Only `n=3,6,9,12,15` |

The C1 request completed, with 13 exact FULL target batches at 3 tokens and
one eager 32-token initial prefill. Engine metrics recorded 20 of 26 draft
tokens accepted and logged both draft decode and draft prefill replay. The
backend reports that CUSTOM cannot fuse multi-step draft decode and rebuilds
metadata between draft steps. The startup warning could not identify an
independent draft KV group; the passing request alone does not settle correct
allocation/reuse for all rejection and mixed shapes.

The worker's first attempt to return per-stage counters failed to serialize
a NumPy int32. Only C1 was tested, and the other requested sizes were not
executed. The observer now normalizes counter dimensions to built-in ints;
pickled RPC was not enabled. The graph planner can also request a diagnostic
union of target `3..48 step 3` and draft-width-one `1..16` via
`--cover-draft-decode`. Backend filtering/rounding may still change the
effective table; acceptance uses observed capture and replay only.

This result is for the original model path. Candidate MRV2 eager and
no-speculation gates remain enabled. A draft bucketing improvement on the
original does not make host route lookup or H2D safe inside graph capture.

The fixed image's `vllm/compilation/breakable_cudagraph.py` explicitly
requires the decorated operation to write to caller-owned output buffers
at stable addresses. It bypasses the eager break when the runtime mode is
`FULL`. The Ascend MRV2 `BreakableACLGraphWrapper` path is opt-in. For 5.2,
the first candidate proof should put route D2H, slot updates, copy and the
native expert combine in one eager segment with an in-place output. It must
prove it sees new router data and valid layer ownership on each replay.
This is a candidate PIECEWISE path to validate; the same decorator does
not enable candidate FULL, including the target's common MTP verify path.

## Attempt 222: target + draft bucket union

With `FULL_DECODE_ONLY` and `sorted({3, 6, …, 48} ∪ {1, 2, …, 16})`,
the original target retained exact FULL captures `(n, 3n)` for all
`n=1…16`. Draft initial captures retained `(n, 3n)` and draft decode
captured every `(n, n)`. The latter expanded from five to sixteen buckets.
All 136 requests (one matched burst per concurrency, 32 input + 32 output
tokens) succeeded. Each requested `n` had at least one exact dispatch and
successful FULL replay from both target verify and draft decode. C4, C8
and C16 each observed 11 exact target replays at their requested `n`.

| Stage | Exact FULL dispatch and replay | Padded FULL | Non-FULL dispatch |
|---|---:|---:|---:|
| Target verify / prefill | 211 | 0 | 31 |
| Draft initial step | 211 | 0 | 31 |
| Draft decode | 242 | 0 | 0 |

The 31 non-FULL dispatches at each of the first two stages were the
eager/prefill/mixed shapes of this run. The engine proposed 3,262 and
accepted 2,701 draft tokens (82.8%). Acceptance by draft position (1,425
and 1,276) gives 1,276 full, 149 partial and 206 zero-acceptance proposals
out of 1,631. Those counters establish original-path execution, not
candidate KV rollback correctness. Results were instrumented and the workload
was only a shape probe. Do not use it for the original fastest-mode ranking.
The engine reported 0.48 GiB for graph capture in this launch. It loaded
the `Qwen3_5MoeMTP` architecture from the same `/models/35b` checkpoint
and reported reusing its single MTP layer for the two draft steps.

`b0-graph-mtp2-222-raw.tar.gz` contains capture descriptors, per-stage
dispatch/replay, metrics, raw output and engine log. The independent audit
is `b0-graph-mtp2-222-audit.json` (`audit_graph_smoke.py`). MTP1, the pure
eager/MTP comparison, systematic mixed/variable-length diagnostics and
candidate replay remain unverified. 5.1 and 5.5 stay open.
