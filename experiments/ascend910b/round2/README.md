# Round 2 preflight

`baseline-manifest.json` links the frozen first-round inputs, source and image
fingerprints. `host-preflight.json` records what was rechecked on arm-lab
without stopping production. The config and index were rehashed this time;
the individual large weight shard hashes in the manifest are from round 1 and
must be rechecked before formal measurements.

From the workspace root:

```powershell
python experiments/ascend910b/round2/freeze_baseline.py
python experiments/ascend910b/round2/graph_launch.py --max-decode-batch 16 --depth 2 --max-batched-tokens 4096
python -m unittest discover -s experiments/ascend910b/round2 -v
```

The graph output is an argument fragment and an expected target verify coverage
table. It does not claim the engine captured or replayed those buckets. Inspect
effective target and draft behavior before using a graph run as a baseline.

After collecting real per-layer route JSONL, run `replay_routes.py TRACE
--training TRAIN --slots 64 128 192` with separate training and evaluation runs.
The fixed-hot policy ranks eviction candidates by a frozen training frequency.
Belady looks ahead at cacheable batches only; overflow traffic is indicative.
The results from the 16 raw per-layer traces and the policy comparison are
indexed in `ROUTE-REPLAY.md`. Follow `C8-DEMAND.md` for the same-window W8
fallback comparison, `H2D-PROBE.md` for the device timing evidence, and
`W4A8-V3.md` for the supplied W4 checkpoint, native kernels and stock
baseline (`W4A8-PREFLIGHT.md` is the earlier historical search). `GRAPH-MTP.md` records
original-path capture/replay and the separate draft decode shape contract.
These artifacts are short diagnostics and do not replace formal samples.

The remote runners are maintenance-window commands; they restore and verify
production in `finally`. `run_demand_remote.py --coalesced` stages distinct
217/218 evidence when the new source is installed under
`round2/demand-04-src`. The version measured in 215/216 is retained in
`demand-board-source-215-216.tar.gz`. The separate 217/218 evidence tests
coalescing and zero speculative traffic with the new counter schema and its
own `demand-board-source-217-218.tar.gz` archive.

W4 gates 2.1–2.3 and diagnostic tasks 3.3–3.5 are complete.
`W4-COPY-LIFECYCLE.md` records the slower pinned staging result.
`W4-G0-TIMING.md` records ordered routing, partial transfer checks and
C8 host timing. `W4-READY-COLD.md` compares split and overlap paths
against synchronous demand and documents why the latter is retained.
The W4 96-slot eager candidate allocates less memory
and delivers substantially lower C8 throughput than stock. Formal
G0/G1 remains open.

`W4-STOCK-MODES.md` measures W4 stock eager / ACL Graph with MTP off,
depth one and depth two on the same input. `GRAPH-MTP.md` covers the
earlier W8 stock graph/MTP2 shape probe. `W8-STOCK-MODES.md` completes the
same six-mode W8 stock matrix. `stock-mtp-inventory.jsonl` records physical
draft dtypes and layer counts for both checkpoints. Candidate graph and MTP
gates and formal G0–G6 measurements remain open.

The final W8 maintenance recovery is in
`production-restored-verify-round2-demand-04.json`. W4 stock recovery
is in `production-restored-w4-232.json`; final W4 candidate recovery
is in `production-restored-w4-233.json`. ModelSlim's earlier systemd
restart recreated the production container; the W4 runner checks the
new exact ID against all other historical identity fields and hashes
before stopping it, then restarts that same ID and rechecks the request.
The follow-up windows include recovery evidence for attempts 235–238.
Reproducible probe sources are archived in `w4-probes-source-235-238.tar.gz`.

`ROUTER-SHADOW.md` records the validated W4/W8 next-layer routing
replay and why the slot screen keeps expert prefetch disabled.

`SLOT-SCREEN.md` and `slot-freeze-242/freeze.json` record the completed
slot screen and freeze W4/112 and W8/128, the 30-cell protocol and sample
hashes. Formal input IDs are stored in `round2/formal-inputs-242` on arm-lab.invalid.

`PIECEWISE-GATE.md` records candidate graph startup and replay attempts 245/246.
The slice works at C1/C4, but the C8/C16 outputs differ. Treat 5.2 as an open
correctness blocker and do not reuse these short cells as formal measurements.

新机 C4 受控调度、C8 回退池重复 H2D 与 D2D 单变量实验证据见 [MIGRATION-ATTRIBUTION.md](MIGRATION-ATTRIBUTION.md)。

CUDA/910B 源码与公开实验对照、CANN 9.2.1 搬运方向真机探针见 [STRATA-CUDA-910B-PERFORMANCE-INVESTIGATION.md](STRATA-CUDA-910B-PERFORMANCE-INVESTIGATION.md)。
