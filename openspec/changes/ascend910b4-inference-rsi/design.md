# Design

## Context

See [proposal.md](proposal.md) for motivation and scope, and [the capability spec](specs/ascend-inference-optimization-loop/spec.md) for observable behavior. The existing `experiments/ascend910b` tree provides benchmark, audit, profiling, remote-run and evidence-freeze entry points. `native-fastpath-ascend910b4` defines the engine-side experiment contract and initial SGLang workload; this change owns candidate orchestration and evidence-based iteration.

CANNBot already has model inference optimization and Ascend C operator optimization workflows. Their agent and domain knowledge are reusable, but they do not replace the project benchmark or its 910B4-specific device guardrails. The initial target is the existing single-card 910B4 W8A8 workload with SGLang as the primary adapter. vLLM-Ascend is a separate adapter and comparison path; scores from different service modes must not be combined.

The worker must identify the actual device architecture and software stack at runtime. Host and container CANN/OPP identities are recorded separately because the current environment can expose different versions at those layers. Architecture facts or support inferred from 910C/950 examples are not accepted as 910B4 validation.

## Goals / Non-Goals

**Goals:**

- Build a repeatable controller around the existing benchmark and evidence scripts.
- Make profiling findings actionable through 910B4-specific diagnostics and CANNBot candidate workflows.
- Isolate candidate changes and keep evaluation, target protection and promotion decisions outside the candidate agent.
- Make each iteration resumable and auditable from its frozen manifest and evidence directory.

**Non-Goals:**

- Implement or refactor inference kernels, SGLang, vLLM-Ascend or CANNBot in this change.
- Let an agent modify its own evaluator, acceptance thresholds, baseline, input corpus or device safety policy.
- Automatically commit, merge, deploy or replace the engine baseline.
- Run concurrent experiments on one 910B4 device or auto-retry after a device protection stop.
- Treat simulator results or another Ascend generation's results as final 910B4 performance evidence.

## Decisions

### 1. Use an outer controller and CANNBot as a candidate provider

The controller owns the iteration state machine, artifact identities, command allowlist, device lock, gates, statistics and final verdict. A CANNBot provider receives a read-only context bundle and a bounded task, then returns a diagnosis, candidate plan or patch. Provider adapters can call the available model-inference and operator-optimization workflows without coupling the controller to one CANNBot prompt or workflow revision.

The first provider contract is deliberately narrow:

- Input: target manifest, selected trace/profile excerpts, current candidate diff, allowed paths, relevant verified and disproven knowledge, and the requested optimization layer.
- Output: one hypothesis, cited evidence, expected affected metrics, risk, validation plan and a patch limited to allowed paths.
- The provider cannot run arbitrary remote commands, change evaluator assets or change the frozen contract.

Alternatives considered: rebuilding a general RSI agent duplicates CANNBot's existing domain workflows; giving an unrestricted agent direct SSH and shell access mixes proposal, execution and adjudication. The provider boundary reuses CANNBot while keeping hardware actions deterministic and reviewable.

### 2. Implement the first controller in Python and reuse project runners

Python is the first control-plane implementation because the existing benchmark, audit, profiling and remote scripts are Python-based. The controller invokes registered commands through a runner interface instead of embedding service-specific shell sequences. A future Rust controller is not part of the initial design: it would add a second runtime before any measurement shows orchestration overhead is material.

The runner has two implementations:

- A local dry-run runner for state-machine and adapter validation without NPU access.
- A 910B worker runner that executes an allowlisted command set in the target environment, returns structured exit status and artifacts, and enforces a single-device lease.

The controller never passes an unrestricted shell prompt to the Agent. Credentials and SSH configuration stay in the runner environment and are not included in Agent context or evidence manifests.

### 3. Use explicit framework and tool adapters

The controller defines stable interfaces for `TargetProbe`, `ServiceAdapter`, `ProfilerAdapter`, `CandidateProvider`, `Runner` and `Evaluator`. The first service adapter wraps the existing SGLang workflow. The vLLM-Ascend adapter uses its own launch, health, correctness and metric mapping; it must produce the same normalized result schema before cross-framework comparison is enabled.

The CANNBot adapter is capability-aware. It records the workflow/tool identity and version used. If the requested task requires a CANNBot operation unsupported on the detected 910B4/CANN combination, the adapter returns an explicit unsupported result and does not treat a 950 example or simulator output as device validation.

### 4. Normalize observations before generating advice

Every observation is tied to a run ID and includes:

- Runtime identity: device model, runtime-reported architecture/SocVersion, driver, firmware, host CANN/OPP, container CANN/OPP, image and source identities.
- Workload identity: model/checkpoint digest, service adapter, launch arguments, prompt/input digest, sequence lengths, batch/concurrency, dtype/quantization, graph mode and resource limits.
- Service metrics: submitted and completed requests, output tokens/s, TTFT, TPOT, end-to-end latency and tail percentiles from the existing benchmark contract.
- Runtime and device observations: graph capture/replay and fallback, ACL activity, metadata transfers, host/device waits, kernel trace, memory use and available msprof counters.

The diagnostic layer maps observations to candidate families, not hard-coded answers. Examples include graph fallback or host waits leading to graph/metadata investigation; MTE or Vector-heavy kernels leading to data movement, tiling or fusion investigation; decode bandwidth pressure leading to weight/KV/attention investigation; and Cube underutilization leading to GEMM shape and dispatch investigation. Each diagnosis stores evidence references, confidence, assumptions and missing measurements. The ranking is deterministic for the same inputs and uses expected gain, evidence confidence, experiment cost and regression risk; the Agent can challenge a diagnosis but cannot rewrite its evidence.

### 5. Model each iteration as a gated state machine

```text
CREATED
  -> PREFLIGHTED
  -> BASELINE_READY
  -> PROFILED
  -> CANDIDATE_READY
  -> BUILD_PASSED
  -> CORRECTNESS_PASSED
  -> DEVICE_RUN_COMPLETE
  -> ADJUDICATED
       |-> NEXT_ROUND
       |-> HUMAN_REVIEW
       |-> STOPPED
```

Any failure moves the iteration to a terminal or recoverable state with a reason and evidence pointer. Restarting resumes from a valid frozen state; it does not silently rerun a protected experiment. User cancellation, iteration/time/compute budget exhaustion, missing evidence, device health failure and no-progress limits are explicit stop causes.

Candidate lifecycle is separate from engine lifecycle. The controller applies a patch only in an isolated scratch checkout or candidate worktree, captures the exact diff, and never writes it into the protected baseline. A passing candidate may seed the next experiment or be exported for human review. No automatic Git commit, merge or deployment is performed.

### 6. Keep correctness and performance adjudication deterministic

Evaluation is a fixed pipeline:

1. Check candidate path allowlist and frozen manifest.
2. Run target build/import/interface checks.
3. Run frozen correctness checks, including token/logit and model state checks required by the target contract.
4. Acquire the exclusive 910B lease and recheck runtime identity, health and affinity.
5. Run the same workload and resource contract against control and candidate in paired AB/BA order, retaining raw samples.
6. Apply the frozen noise, confidence, performance and per-scenario regression rules.
7. Run independent confirmation for a candidate selected for promotion.

The tool-level contract references target-specific thresholds instead of inventing universal speedup percentages. For the initial fastpath workload, the existing `native-fastpath-ascend910b4` acceptance contract remains authoritative. Exploratory candidates that improve one metric but fail another are recorded with their trade-off, not relabeled as a win.

### 7. Enforce device protection in the worker

Before each run, the worker checks exclusive device ownership, actual process affinity, target identity and health. It applies the repository CPU range `0-7,12-31` and verifies the resulting affinity rather than trusting the requested setting. During a run it monitors the existing health/temperature protection policy. A non-OK health state, the repository's 100 C experiment stop line, affinity drift or device error stops the current run and drains the queued runs. The worker records stop evidence and requires a human recovery check; it does not retry.

The control plane schedules at most one formal device run at a time. CPU-only planning and validation can proceed without holding the device lease. Simulators and lightweight checks can reject candidates early, but only the target 910B4 worker can produce final device performance evidence.

### 8. Store artifacts as immutable run records

The first implementation uses the existing file-oriented evidence layout rather than introducing a database. Each task has a frozen manifest and each iteration has its own directory containing:

- `candidate.json`: hypothesis, evidence references, allowed paths, expected effects and provider identity.
- `patch.diff`: exact proposed change.
- `runs/<run-id>/`: command record, environment identity, raw benchmark output, correctness output, profiler artifacts and normalized metrics.
- `decision.json`: gate results, statistical comparison, promotion/stop decision and reason.
- `knowledge.jsonl`: append-only verified wins, disproven candidates and unverified hypotheses with applicability tags.

Verified knowledge is derived only from adjudicated evidence. Unverified proposals remain labeled as hypotheses and cannot be supplied as proven gains. Secrets, tokens and unrestricted environment dumps are excluded from stored context.

## Risks / Trade-offs

- [CANNBot workflow APIs or 910B4 support change] -> Pin provider/workflow identity per run, probe capabilities before use and fail closed when unsupported.
- [Service adapters normalize metrics incorrectly] -> Keep raw service outputs, validate normalized metrics against the existing harness and prohibit cross-adapter score comparison until mapping checks pass.
- [Single-board queue limits iteration throughput] -> Run cheap static/build/correctness gates before leasing the NPU, enforce per-run budgets and report queue time separately from device time.
- [Benchmark noise or thermal drift creates false winners] -> Use paired AB/BA order, raw samples, health/temperature records and independent confirmation; stop instead of retrying after protection events.
- [Agent exploits or edits the evaluation path] -> Enforce filesystem allowlists outside the Agent, hash frozen evaluator inputs and reject any candidate that changes protected assets.
- [Local run history contains sensitive environment data] -> Persist a minimal allowlisted identity manifest and redact credentials and unrelated environment variables.
- [A locally faster kernel regresses service-level behavior] -> Require service-level correctness and performance confirmation after operator-level screening.

## Migration Plan

1. Inventory and wrap existing benchmark, audit, profiling and remote-run scripts behind read-only adapter contracts; add a local dry-run runner.
2. Implement target probing and frozen manifest generation; validate host and container identities separately and verify the actual CPU affinity on the worker.
3. Add SGLang service and profiler adapters and produce a baseline report matching existing evidence outputs.
4. Add CANNBot provider integration and 910B diagnosis rules; in the first live mode, emit candidate plans without applying patches.
5. Enable isolated candidate patches, build and correctness gates, then the single-device paired benchmark and deterministic adjudicator.
6. Run one bounded 910B4 smoke iteration, review its complete artifacts, then allow configured multi-round optimization budgets.
7. Add or enable the vLLM-Ascend adapter only after its normalized metrics and correctness mapping are validated independently.
8. Export passing candidates as reviewable diffs and evidence bundles; rollback means discarding the candidate workspace and restoring the frozen baseline identity.

## Open Questions

- The exact CANNBot workflow invocation/API available in the target environment will be resolved in the provider integration spike. The adapter contract and trust boundaries do not depend on a specific invocation mechanism.
- Additional SGLang/vLLM service metrics can be added after the first normalized baseline identifies fields missing from the existing benchmark contract.
