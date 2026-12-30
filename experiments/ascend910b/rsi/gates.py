"""Pre-performance build and correctness gates."""

from __future__ import annotations

import math
from pathlib import Path
import re

from .contracts import ContractError, canonical_digest
from .evidence import EvidenceBundle
from .iteration import IterationState
from .workspace import CandidateSpace


def build_gate(exit_code: int, artifact_digest: str | None) -> dict:
    passed = (type(exit_code) is int and exit_code == 0 and isinstance(artifact_digest, str)
              and bool(re.fullmatch(r"sha256:[a-f0-9]{64}", artifact_digest)))
    return {"passed": passed, "gate": "build", "reason": "build artifact frozen" if passed else "build failed or artifact digest missing"}


def _difference(a, b, tolerance, path):
    if isinstance(a, list):
        if not a or not isinstance(b, list) or len(a) != len(b):
            return f"shape:{path}"
        for i, (left, right) in enumerate(zip(a, b)):
            failure = _difference(left, right, tolerance, f"{path}[{i}]")
            if failure:
                return failure
    elif isinstance(a, str):
        if not a or a != b:
            return f"difference:{path}"
    elif (any(type(v) not in (float, int) or not math.isfinite(v) for v in (a, b))
          or abs(a - b) > tolerance):
        return f"difference:{path}"
    return None


def correctness_gate(baseline: dict, candidate: dict, tolerances: dict[str, float]) -> dict:
    if not tolerances:
        raise ContractError("empty correctness contract")
    failures = []
    for key, tolerance in tolerances.items():
        if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
            raise ContractError(f"invalid tolerance: {key}")
        if key not in baseline or key not in candidate:
            failures.append(f"missing:{key}")
            continue
        difference = _difference(baseline[key], candidate[key], tolerance, key)
        if difference:
            failures.append(difference)
    return {"passed": not failures, "gate": "correctness", "failures": failures}


def gated_measurement(state: IterationState, bundle: EvidenceBundle, space: CandidateSpace,
                      reference: dict, frozen_sha: str, *, build, evaluate, measure):
    """Only trusted controller callbacks can build, evaluate, or dispatch measurements."""
    checkpoint = bundle.path / "state.json"
    if state.status != "candidate-ready" or bundle.run_id != state.iteration_id:
        raise ContractError("candidate is not ready for this run")
    state.evidence_ref = f"{bundle.task_id}/{bundle.run_id}"
    try:
        space.verify()
        tolerances = reference["tolerances"]
        fields = {"output", "token_ids", "logits", "routes", "state"}
        if (canonical_digest(reference) != frozen_sha or set(tolerances) != fields
                or any(tolerances[k] != 0 for k in ("output", "token_ids", "routes"))
                or not reference.get("cases")):
            raise ContractError("invalid or changed frozen correctness contract")
        bundle.write_json("correctness/reference.json", reference)
        code, artifact = build(space.source)
        digest = None
        if code == 0 and isinstance(artifact, Path) and artifact.is_file() and artifact.stat().st_size:
            digest = "sha256:" + EvidenceBundle.digest(artifact)
        result = build_gate(code, digest)
        bundle.write_json("build.json", dict(result, exit_code=code, artifact_digest=digest, source_sha=space.source_sha))
        if not result["passed"]:
            state.transition("build-failed", result["reason"])
            return None
        space.verify()
        state.transition("build-passed")
        state.save(checkpoint)
        for i, case in enumerate(reference["cases"]):
            if not all(case.get(k) for k in ("input_sha", "shape", "operator")):
                raise ContractError("missing correctness evidence identity")
            observed = evaluate(artifact, case["input_sha"])
            result = correctness_gate(case["expected"], observed, tolerances)
            bundle.write_json(f"correctness/case-{i}.json", dict(result, observed=observed, case=i))
            if not result["passed"]:
                state.transition("correctness-failed", f"case {i}: {result['failures'][0]}")
                return None
        if canonical_digest(reference) != frozen_sha or digest != "sha256:" + EvidenceBundle.digest(artifact):
            raise ContractError("artifact or reference changed during correctness checks")
        space.verify()
        bundle.write_json("correctness/passed.json", dict(reference_sha=frozen_sha, artifact_digest=digest,
                                                           cases=len(reference["cases"]), patch_sha=space.patch_sha))
        state.transition("correctness-passed")
        state.transition("measuring")
        state.save(checkpoint)
        return measure(artifact, state, checkpoint)
    except (Exception, KeyboardInterrupt) as error:
        if state.status in {"candidate-ready", "build-passed", "measuring"}:
            stop = {"candidate-ready": "build-failed", "build-passed": "correctness-failed",
                    "measuring": "interrupted"}[state.status]
            state.transition("cancelled" if isinstance(error, KeyboardInterrupt) else stop, type(error).__name__)
        raise
    finally:
        if bundle.path.exists():
            state.save(checkpoint)
