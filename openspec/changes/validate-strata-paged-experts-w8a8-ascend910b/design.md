# Design

## Context

See [proposal.md](proposal.md) for the change motivation and scope, and [W8 paging capability](specs/w8a8-paged-expert-validation/spec.md) for observable requirements.

The target is the single 910B4-1 device (arch22 / DAV_2201), CANN 9.0.0, current SGLang image `quay.nju.edu.cn/ascend/sglang@sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5`. The image's actual SGLang checkout is `8993f790be4cb25a955d90c9cde6882d2dcddb99`; this exact digest and checkout are the baseline identity even if the mutable image tag differs.

The read-only W8 checkpoint is `/home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical`, resolving to the ModelScope `Eco-Tech--Qwen3.6-35B-A3B-w8a8` snapshot. It has ten safetensors shards, approximately 38 GiB on disk. The recorded `config.json` SHA-256 is `93a4693fa9d8392fbfccd4b3c9873f4bfdcb14fdede978b123d07d19675efe99`; the index SHA-256 is `375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038`. Rehash all shards before formal runs. The server has about 62 GiB physical RAM; do not assume the full host expert store is pinned or resident without measuring startup and serving peak.

The existing W8 eager statefix evidence covers single-request behavior only. The archived C4/C8/C16 eager audit belongs to W4, so this change must generate independent W8 baselines. The common GDN statefix source is mounted at `/usr/local/python3.11.15/lib/python3.11/site-packages/sgl_kernel_npu/fla/fused_sigmoid_gating_recurrent_decode_optimized.py`; preserve its exact diff and hash. The original image remains immutable.

Primary upstream reference is SGLang PR #55217 commit `787eac487754c4936965a680555dcd7c7ba785fa`. Its series covers Ascend runner integration, W8A8 NZ handling, mapped-host/sparse copy and device gather. Treat the commit as an implementation reference, not proof that the exact ModelSlim W8 scheme works on this image and arch22. Do not stack #55346's BF16 ND-specific graph implementation into this port by default. The upstream paged-expert implementation rejects speculative decoding; MTP2 paging is outside this change's pass criteria.

## Goals / Non-Goals

**Goals:**

- Produce three reproducible execution identities: original stock image, B0 statefix image, and isolated W8 paging candidate.
- Port the minimum #55217 functionality onto the pinned checkout, retaining a reviewable patch series and exact build context.
- Prove the W8 field layout and modelslim method dispatch on the target image, then validate paging eager and graph-only.
- Measure correctness, actual HBM savings, equal-HBM committed throughput and tail latency, host/pinned memory and stability.
- Demonstrate rollback to the immutable stock/B0 identity and validate service recovery.

**Non-Goals:**

- Change or replace the existing W4 change or reinterpret its results as W8 results.
- Enable MTP2 paging, combine paging with speculative decoding, support W4 scale-bias fields, arch35/950 or multiple devices.
- Deploy to production, alter the source checkpoint, or claim large-model Flash success.
- Assume MemFabric is installed or available on this host; it is a separate backend measurement only if preflight proves availability.

## Decisions

### Source and patch integration

Use a separate SGLang source worktree/repository rooted at the image's exact checkout. Create a named local branch for the W8 port. Fetch the fixed #55217 commit and inspect its merge base and ordered file/commit diff against the target checkout. Prefer applying the smallest coherent commit subset in dependency order; if commits cannot apply cleanly, create a maintained backport patch series. Do not update the pinned base or modify files in the running container. Record commit IDs, patch hashes, build command, resulting image ID and package/module hashes.

The patch landing areas are expected to include:

- `python/sglang/srt/layers/moe/paged_experts/` for format detection, residency/store and orchestration.
- `python/sglang/srt/layers/moe/moe_runner/ascend.py` for the native Ascend runner contract.
- `python/sglang/kernels/ops/moe/paged_experts_npu*.py` for host pointer registration, route/slot plans, sparse page-in and mapped gather.
- `python/sglang/srt/hardware_backend/npu/quantization/moe_methods.py` only if the pinned checkout's ModelSlim W8 method needs explicit bridging.

These are expected upstream landing points, not permission to assume compatibility. First capture runtime type, actual W8 fields, shape, dtype, ACL format, strides/storage bytes and per-expert physical row descriptors. Compare them with the format adapter's exact supported contract.

### Three container identities

1. **Stock**: immutable original image digest, used to reproduce the unpatched baseline behavior only.
2. **B0-W8**: derived image with only the already-validated GDN statefix; this is the formal full-resident comparison.
3. **P-W8**: derived from the same B0 source/image recipe, adding only the isolated #55217 port and explicit backend configuration.

Each run records `docker image inspect`, container ID, checkout/patch hashes, Python `module.__file__` and hash, W8 checkpoint manifest, launch arguments, effective environment, and selected transfer backend. A candidate run is invalid if imports resolve to stale files or if the requested backend silently falls back.

### Host store and page-in backend

Keep the original checkpoint mounted read-only. Establish an explicit memory budget before startup using measured free RAM, memlock limit, checkpoint mappings, host expert store, pinned buffers, worker memory and runtime peak. The roughly 38 GiB checkpoint plus a full host expert copy can exceed safe host headroom; identify whether the implementation uses mmap, a duplicate tensor store, pinned allocation or another representation before starting full service.

Test transport separately on a frozen route and identical W8 physical rows: baseline synchronous `aclrtMemcpy`, pre-registered/pinned asynchronous H2D, and mapped-host gather. MemFabric is conditional on preflight confirming the package/device/API is present. Preserve a single logical page-in contract so the runner is not coupled to one transport. Audit address registration lifecycle, format metadata, stream ordering, copy-ready/consumed events, slot generation, partial failure and fallback. Report actual H2D bytes; mapped gather may reduce copies while increasing device reads of host memory.

### W8 execution sequence

1. **W8 B0 correctness baseline**: use common statefix and eager mode; verify frozen prompt logits/token sequence and short answers. Run C1 then C4/C8/C16 with real decode row observations. This is mandatory before comparing P.
2. **Single-layer P eager**: use the exact W8 loader and quant method; compare all-hit routing, miss routing, duplicate experts, slot overflow, layer invalidation and injected copy failure against same-weight B0. Verify both packed INT8 NZ matrices and both BF16 scale tensors. Record whether scale/bias tensors exist for this checkpoint; do not infer a four-field contract solely from layer 0. Compare output, route weights and row mapping.
3. **W8 full-model P eager**: run only after the single-layer gates pass. Capture a frozen route trace and compare output/logits and state with W8 B0. Any incorrect or stale slot fails the gate.
4. **Graph-only**: first graph-test W8 B0 independently. Then run P-W8 with the same memory backend as eager, validating actual graph replay under all-hit and page-in traffic, fixed addresses, graph/eager transitions, capacity edge and fallback. Record actual captured/replayed batch sizes rather than configured buckets.
5. **Formal resource/performance**: measure both equal-KV memory (net HBM reduction) and equal-total-HBM throughput; do not mix these comparisons. For every workload record committed token/s, P95 TTFT/TPOT/E2E, success/errors, actual graph replay/fallback, HBM allocation/peak and host/pinned RSS. MTP is off in formal P runs.

Retain existing project thresholds G0/G1/G2/G3/G5/G6 as defined in [the W4 parent validation design](../validate-strata-hybrid-experts-ascend910b/design.md), but calculate all bytes, slot breakpoints, memory caps and throughput from W8 measurements. Do not reuse W4's 112-slot/53.73-MiB result as W8 evidence. Report G4 capacity separately. G6 compares with same-host tuned vLLM-Ascend only if a matching W8 checkpoint/config and valid recovery window are available; otherwise mark G6 not measured with reason, not passed.

### Rollback

Never overwrite or retag the pinned image. Keep source patches and generated candidate image separate. On failure, stop and remove only the uniquely named experiment container after verifying its recorded ID; do not stop an unrelated service. Recreate B0 from the recorded immutable base and statefix patch. If a pre-existing service was stopped for the window, restore its original container identity/configuration and verify its health endpoint plus a frozen short request. Preserve failed candidate logs and hashes.

## Risks / Trade-offs

- **Host RAM pressure** → Measure the representation and peak before model startup; prefer mmap/zero-copy where proven, cap pinned buffers, and abort before service if projected peak exceeds the agreed reserve.
- **ModelSlim wrapper is not recognized by the adapter** → Add a narrow adapter only after runtime type/field inspection; unit-test recognition and reject unsupported layouts loudly.
- **NZ physical row accounting is wrong** → Compare storage bytes/format/strides and round-trip every expert field before compute; validate weighted output against full-resident W8.
- **Backend silently falls back or changes during capture** → Instrument backend selection and effective transfer calls; require explicit backend evidence per run.
- **Graph captures but does not replay page-in correctly** → Compare B0 graph separately, then candidate graph-only, trace replay/fallback and verify slot generation after transitions.
- **#55217 history differs from the target checkout** → Record merge-base and patch application results; backport only required files and retain the exact patch series for rollback/review.
- **MTP is unsupported by the paging contract** → Keep MTP disabled for formal candidate runs; state MTP2 paging as unsupported/unmeasured in final results.

## Migration Plan

1. Read-only preflight: verify no conflicting service/NPU process, disk and RAM, image digest, W8 shard/index hashes, CANN and memlock. Do not stop a service until its identity and restoration procedure are captured.
2. Build B0-W8 from the immutable base and statefix; record a reproducible manifest and validate eager W8 output.
3. Establish W8 B0 C1/C4/C8/C16 eager baselines and B0 graph-only baseline.
4. Create the isolated SGLang port branch from the exact checkout, integrate the fixed #55217 reference, build P-W8 and audit imports/backend.
5. Run unit/layout tests, single-layer eager paging, then full-model eager and graph-only gates. Stop at the first correctness or resource failure and preserve evidence.
6. Run formal memory/performance/stability matrices only for a correctness-passing candidate.
7. Roll back to B0 or restore the pre-experiment service; verify health and frozen request, then record recovery evidence.

## Open Questions

None that block the planned W8 eager and graph-only validation. MTP2 paging remains a separate follow-up decision.
