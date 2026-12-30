## Context
Depends on validated W8 B0, K and P. Use Strata 13eedf55 for grouping/rebalance and SGLang 787eac48 for paging. New behavior is opt-in; MTP disabled in formal candidate runs.
## Goals / Non-Goals
Quantify net HBM and committed throughput at C8/C16; 35B provides a correctness oracle, not a Flash deployment claim.
## Decisions
ExpertStore and immutable RoutePlan track generation, expert ID, row and weight. Choose CPU or NPU via frozen per-shape costs with switching hysteresis. Record D2H activation, per-route FP32 H2D, hot/cold service intervals and overlap before compact return or CPU aggregation. Keep failed copies unpublished. Compare fixed, LRU, decayed popularity, bounded swaps, prefill streaming and prefetch against best fixed policy. Validate eager first; segment NPU graphs around CPU work, label fallback. Serialize NPU runs. Restrict total host RAM to 48 GiB with no additional swap.
## Risks / Trade-offs
Control overhead, competing DRAM reads and graph breaks may erase per-kernel gains. CPU reduction can reorder sums; gate each layout against B0. Freeze workload and policy before validation.
## Migration Plan
Run H0-H3, tune S0-S6, freeze H. Use parent G0-G6 and same-mode 30-cell AB/BA protocol. Compare cross-engine G6 only with valid W8 control; unmeasured gates cannot pass. Keep image identities and frozen request for rollback.
