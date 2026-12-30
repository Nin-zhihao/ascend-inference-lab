# Hybrid expert placement and execution
## Why
Weight paging and computing cold experts have different break-even points. Choose from measured exposed costs and validate service gains on a held-out workload.
## What Changes
Integrate validated K/P executors with bounded placement, asynchronous merge, offline policy and formal recovery tests.
## Capabilities
### New Capabilities
- `costed-hybrid-experts`: route-preserving heterogeneous execution and same-mode service validation.
### Modified Capabilities
None.
## Impact
A separate H image and branch; reuse frozen W8 B0 and leave pinned stock unchanged.
