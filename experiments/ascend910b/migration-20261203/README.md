# Strata / vLLM Ascend migration runbook (2026-12-03)

Target: `labuser@x86-lab.invalid` (`x86-lab`), one Ascend 910B (arch22), 64 GiB HBM.
Source: `arm-lab.invalid` (`armuser@arm-lab.invalid`), used only as a read-only evidence source.

## Migration gates

1. Freeze the new host using the amd64 vLLM Ascend 0.30 image digest recorded in `manifest.json`.
2. Preserve existing containers and model directories; build an independent migration root under `/home/labuser/workspace/strata-910b-migration-20261203`.
3. Reuse and hash-verify the existing W4 and W8 shards. Copy only W4 metadata that differs from the frozen source.
4. Transfer the archived Strata evidence and source overlay with a compressed SSH relay. Do not forward credentials or alter the old production service.
5. Run a native NPU smoke test, then a stock vLLM baseline, then the Strata candidate. Capture both eager and graph+MTP2 profiles. The graph capture set must include the full target/draft union for every concurrency tested.
6. Record NOT_REPRODUCED for any old result that cannot be reproduced on the new host; never overwrite old evidence.

## Acceptance

- Environment: 910B arch22, CANN/driver/container versions recorded, image digest pinned.
- Correctness: native probe and short deterministic prompt pass; candidate output and logits are compared with the stock control, with mismatch counts retained.
- Performance: C1/C4/C8/C16 at short diagnostic length and graph+MTP2 C4/C8/C16 at the configured benchmark length; report TTFT, TPOT, throughput, p50/p95, HBM peak, host RSS, cache hit/miss and transfer bytes.
- Migration integrity: every transferred file has a SHA256 manifest; weight shard hashes must match the frozen manifest; source commit/patch hashes are recorded.
- Resource rule: no swap growth and no unexplained host-memory pressure during W8 host-expert tests.

The execution scripts are intentionally standalone. Existing historical scripts retain their old defaults and are not edited in place.
