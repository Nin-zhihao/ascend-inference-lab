## Context
B0 is the pinned W8 statefix baseline specified in ../validate-strata-paged-experts-w8a8-ascend910b/design.md. The historical KT BF16 executor changes arithmetic; GGUF Q8_0 is not ModelSlim.
## Goals / Non-Goals
Prove K1-K6 on arch22 with original bytes; no requantized weights, BF16 substitution or whole-store duplication.
## Decisions
Use original gate/up/down with BF16-rounded per-channel scales; verify the native intermediate activation, scale dtype and offset handling using a staged NPU oracle. Refuse unknown layouts. Compare scalar, widening AVX2 and signed-corrected AVX-VNNI inner products. Compute reusable weight sums once; measure packing and resident bytes independently. Use grouped jobs and pinned workers only after integer and BF16 gates pass. Build K from B0; record module hash and disassembly.
## Risks / Trade-offs
Activation rounding and signed dot overflow can silently change greedy decoding. Inspect every projection and saturation tests before timing. Shared activation transport and CPU/NPU contention require a separate mixed timing.
## Migration Plan
Test K1-K3 then packaging, grouped tokens and topology sweep; 10 warmups and 100 samples per layer configuration. Stop service integration on G0/G1 failure. Stop extending K if it loses across real routes even with overlap. Roll back by stopping only the isolated K instance.
