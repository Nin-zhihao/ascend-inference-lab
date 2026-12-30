# Same-checkpoint CPU cold experts
## Why
The prior cold path used BF16 on CPU while hot experts used a different arithmetic. Measure ModelSlim W8 directly before choosing between moving activations and moving weights.
## What Changes
Add opt-in CPU expert execution, integer oracles and dispatch evidence on the i9-14900KF. Keep W4 artifacts intact.
## Capabilities
### New Capabilities
- `modelslim-cpu-experts`: CPU integer execution with parity and an audited host budget.
### Modified Capabilities
None.
## Impact
Internal SGLang CPU extension in a derived K image. Single arch22 NPU, no new HTTP API.
