"""Frozen fastpath throughput comparison. Measurement is supplied by a trusted worker."""

from copy import deepcopy
import math
from pathlib import Path
import re
import statistics

from .contracts import ContractError, canonical_digest
from .adapters import read_json
from .evidence import EvidenceBundle, redact
from .guards import require_service_identity
from .iteration import IterationState
from .services import service_metric
from .workspace import CandidateSpace


CELLS = ("1024-128-c8", "1024-128-c16", "8192-1024-c8", "8192-1024-c16")
PHASES = ("screen", "confirm")
FASTPATH = "openspec/changes/native-fastpath-ascend910b4/specs/native-910b4-fastpath/spec.md"


def validate_policy(policy: dict) -> None:
    identity = policy["identity"]
    require_service_identity(identity, identity)
    if (identity["framework"] != "sglang" or identity["mode"] != "graph"
            or identity.get("source_schema") != "sglang.w8_service_cell/v1"
            or type(policy["rounds"]) is not int or not 3 <= policy["rounds"] <= 100
            or any(type(policy[key]) not in (float, int) or not 0 < policy[key] < 1
                   for key in ("noise_fraction", "alpha"))):
        raise ContractError("invalid fastpath policy")
    digests = [identity["contract_digest"], policy["baseline_sha"], policy["candidate_sha"]]
    for phase in PHASES:
        if set(policy[phase]) != set(CELLS):
            raise ContractError("incomplete fastpath matrix")
        digests.extend(policy[phase].values())
    if any(not isinstance(d, str) or not re.fullmatch("[0-9a-f]{64}", d) for d in digests):
        raise ContractError("missing frozen digest")
    if set(policy["screen"].values()) & set(policy["confirm"].values()):
        raise ContractError("confirmation requires independent inputs")


def _schedule(policy, phase):
    for cell in CELLS:
        for i in range(policy["rounds"]):
            for arm in ("AB" if i % 2 == 0 else "BA"):
                yield dict(phase=phase, cell_id=cell, pair=i, arm=arm,
                           population_sha=policy[phase][cell],
                           artifact_sha=policy["baseline_sha" if arm == "A" else "candidate_sha"])


def _check_sample(policy, expected, row, seen):
    require_service_identity(policy["identity"], row)
    if (any(row.get(k) != v for k, v in expected.items()) or row.get("scope") != "formal"
            or row.get("status") != "ok" or row.get("passed") is not True or row.get("failed") != 0
            or row.get("guard_passed") is not True or not row.get("run_id") or row["run_id"] in seen
            or not row.get("evidence_ref") or row["evidence_ref"] in seen):
        raise ContractError("unexpected order, identity, incomplete or reused measurement")
    seen.update((row["run_id"], row["evidence_ref"]))
    cell = row["cell"]
    shape = f"{cell['input_tokens']}-{cell['output_tokens']}-c{cell['concurrency']}"
    obs = row["observed"]
    if (shape != expected["cell_id"] or cell["requests"] != row["valid"] or row["valid"] != row["attempted"]
            or row["valid"] < cell["concurrency"] or obs["steps"] != obs["graph_steps"] or obs["steps"] <= 0
            or str(cell["concurrency"]) not in obs["decode_rows"] or row["fallback_count"] != 0
            or any(type(row[k]) is not int or row[k] <= 0 for k in ("peak_hbm_bytes", "peak_rss_bytes"))
            or not re.fullmatch("[0-9a-f]{64}", row["output_population_sha"])):
        raise ContractError("incomparable workload, resources or graph coverage")
    for key in ("ttft_s", "tpot_ms", "e2e_s"):
        service_metric(row, key, "p95")
    wall = service_metric(row, "wall_s")
    if wall <= 0 or not math.isclose(service_metric(row, "output_tokens_s"), row["valid"] * cell["output_tokens"] / wall):
        raise ContractError("invalid committed throughput")


def _score(rows, policy):
    cells, wins, regressions = {}, [], []
    for cell in CELLS:
        samples = [r for r in rows if r["cell_id"] == cell]
        if any(r["cell"] != samples[0]["cell"] or r["output_population_sha"] != samples[0]["output_population_sha"]
               for r in samples):
            raise ContractError("output or request population drift")
        a, b = ([r["output_tokens_s"] for r in samples if r["arm"] == arm] for arm in "AB")
        ratios = [y / x for x, y in zip(a, b, strict=True)]
        median = statistics.median(ratios)
        # Exact one-sided sign test: ties at the frozen noise margin count against the candidate.
        n = len(ratios)
        better = sum(r > 1 + policy["noise_fraction"] for r in ratios)
        p = sum(math.comb(n, k) for k in range(better, n + 1)) / 2**n
        cells[cell] = dict(ratios=ratios, median=median, p_above_noise=p, above_noise=better)
        if median >= 1.15 and median > 1 + policy["noise_fraction"] and p <= policy["alpha"]:
            wins.append(cell)
        if median < .95:
            regressions.append(cell)
    return dict(cells=cells, wins=wins, regressions=regressions, passed=len(wins) >= 2 and not regressions)


def compare(policy: dict, sample) -> dict:
    """Run or replay exactly the same schedule, stopping after an unsuccessful screen."""
    policy = deepcopy(policy)
    validate_policy(policy)
    stages, seen, ids = {}, set(), []
    for phase in PHASES:
        rows = []
        for request in _schedule(policy, phase):
            row = sample(dict(request))
            _check_sample(policy, request, row, seen)
            ids.append(row["run_id"])
            rows.append(row)
        stages[phase] = _score(rows, policy)
        if not stages[phase]["passed"]:
            break
    replicated = sorted(set(stages["screen"]["wins"]) & set(stages.get("confirm", {}).get("wins", [])))
    passed = len(replicated) >= 2 and all(s["passed"] for s in stages.values())
    return dict(stages=stages, replicated=replicated, run_ids=ids, policy_sha=canonical_digest(policy),
                verdict="eligible-for-review" if passed else "rejected",
                reason="confirmed paired gains" if passed else f"{phase}: insufficient replicated gains or regression")


def run_pairs(state: IterationState, bundle: EvidenceBundle, policy: dict, frozen_sha: str, invoke) -> dict:
    policy = deepcopy(policy)
    if (canonical_digest(policy) != frozen_sha or state.status != "measuring" or state.runs_used
            or state.iteration_id != bundle.run_id):
        raise ContractError("unapproved or already started paired schedule")
    validate_policy(policy)
    checkpoint = bundle.path / "state.json"
    gate = read_json(bundle.path / "correctness/passed.json")
    if gate.get("artifact_digest") != "sha256:" + policy["candidate_sha"]:
        raise ContractError("candidate has not passed the frozen correctness gate")
    bundle.write_json("policy.json", policy)

    def send(request):
        name = f"runs/{state.runs_used:04d}.json"

        def execute():
            row = invoke(request)
            bundle.write_json(name, row)
            return row

        return state.dispatch(checkpoint, name, execute)

    try:
        verdict = compare(policy, send)
        state.transition("device-run-complete")
        bundle.write_json("comparison.json", verdict)
        state.transition("adjudicated")
        if verdict["verdict"] == "rejected":
            state.transition("rejected", verdict["reason"])
        return verdict
    except Exception as error:
        if state.status in {"measuring", "device-run-complete"}:
            state.transition("missing-evidence", str(error))
        raise
    finally:
        state.save(checkpoint)


def finalize(state: IterationState, bundle: EvidenceBundle, baseline_id: str, space: CandidateSpace) -> dict:
    """Recompute the verdict from saved samples and seal it before exposing any review output."""
    if bundle.run_id != state.iteration_id or state.status not in {"adjudicated", "rejected"}:
        raise ContractError("no completed comparison for this iteration")
    space.verify()
    baseline = EvidenceBundle(bundle.root, bundle.task_id, baseline_id).restore(require_baseline=True)
    frozen = baseline["artifacts"]["contract.json"]
    policy = read_json(bundle.path / "policy.json")
    gate = read_json(bundle.path / "correctness/passed.json")
    build = read_json(bundle.path / "build.json")
    plan = read_json(bundle.path / "candidate.json")
    spec_sha = EvidenceBundle.digest(Path(__file__).resolve().parents[3] / FASTPATH)
    if (baseline["index"]["target_id"] != policy["identity"]["target_id"]
            or frozen["source_sha"] != space.baseline_sha or frozen["policy_sha"] != canonical_digest(policy)
            or frozen["fastpath_sha"] != spec_sha or frozen["reference_sha"] != gate["reference_sha"]
            or gate["patch_sha"] != space.patch_sha or gate["artifact_digest"] != "sha256:" + policy["candidate_sha"]
            or build["passed"] is not True or build["artifact_digest"] != gate["artifact_digest"]
            or build["source_sha"] != space.source_sha or not plan.get("candidate_id")):
        raise ContractError("review evidence does not match frozen contract")
    recorded = read_json(bundle.path / "comparison.json")
    rows = [read_json(bundle.path / f"runs/{i:04d}.json") for i in range(state.runs_used)]
    iterator = iter(rows)
    verdict = compare(policy, lambda request: next(iterator))
    if verdict != recorded or len(verdict["run_ids"]) != len(rows):
        raise ContractError("comparison replay failed")
    passed = verdict["verdict"] == "eligible-for-review"
    if passed != (state.status == "adjudicated"):
        raise ContractError("iteration and comparison disagree")
    diff = space.patch.read_bytes().decode("utf-8")
    if redact(diff) != diff:
        raise ContractError("review diff requires manual secret inspection")
    bundle.write_json("patch.json", dict(diff=diff, sha256=space.patch_sha))
    decision = dict(schema_version=1, decision_id=bundle.run_id, **verdict,
                    promotion="manual-review-only" if passed else "none", diff="patch.json",
                    patch_sha=space.patch_sha, evidence_dir=f"{bundle.task_id}/{bundle.run_id}",
                    acceptance=dict(path=FASTPATH, sha256=spec_sha, min_ratio=1.15, min_cells=2, max_regression=.05))
    bundle.write_json("decision.json", decision)
    if passed:
        state.transition("promoted-for-review", verdict["reason"])
    state.save(bundle.path / "state.json")
    bundle.seal(target_id=policy["identity"]["target_id"], candidate_id=plan["candidate_id"],
                baseline_run_id=baseline_id, status="candidate" if passed else "rejected", reason=verdict["reason"])
    return bundle.restore()["artifacts"]["decision.json"]
