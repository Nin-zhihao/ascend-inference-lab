# 2026-12-04 validation status

- [x] vLLM Ascend 0.30 amd64 image inspected: digest and architecture match the frozen target.
- [x] 0.30 container NPU smoke: PASS.
- [x] W4/W8 model and metadata hash verification: PASS.
- [x] Stock W4 eager C1/C4/C8/C16 short diagnostic: PASS (all requests successful).
- [x] Stock W4 graph + MTP2 C1/C4/C8/C16 short diagnostic: PASS; target/draft replay evidence captured.
- [x] Strata W4 112-slot eager C1/C4/C8/C16 short diagnostic executed.
- [ ] Strata correctness gate: FAIL. Text equality was C1 1/1, C4 1/4, C8 3/8, C16 3/16.
- [ ] Candidate graph/MTP2 and formal performance acceptance: NOT RUN after correctness failure; guard remains enabled.

Raw evidence is under `/home/labuser/workspace/strata-910b-migration-20261203/runs/validation-20261204`; summary is `VALIDATION-REPORT-20261204.json`.
