"""Offline checks for a one-shot Graph C8 baseline replay, never a candidate verdict."""

import json
import re
from pathlib import Path

from .adapters import read_json
from .contracts import ContractError, SCHEMA_VERSION, validate_record
from .evidence import EvidenceBundle
from .gates import correctness_gate
from .iteration import IterationState
from .services import load_graph_baseline
from .worker_remote import (CPUSET, GRAPH_CELL, GRAPH_OUTPUT_POPULATION_SHA,
                            STOP_TEMPERATURE_C, check_guard, verify_graph_outputs)


def _rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ContractError(f"expected record array: {path.name}")
    return rows


def check_samples(npu: list, monitor: list) -> dict:
    if not npu or len(npu) != len(monitor):
        raise ContractError("missing paired health samples")
    previous = -1
    for device, service in zip(npu, monitor):
        check_guard(device["health"], device["temperature_c"], frozenset(device["actual_cpus"]))
        if (not previous < device["monotonic_s"] <= service["monotonic_s"] or not service["pids"]
                or service["container_cpuset"] != CPUSET or service["process_allowed_cpus"] != CPUSET
                or any(device[k] != service[k] for k in ("health", "temperature_c"))):
            raise ContractError("inconsistent service monitor")
        previous = service["monotonic_s"]
    return dict(samples=len(npu), peak_c=max(row["temperature_c"] for row in npu), affinity=CPUSET)


def review_smoke(job: EvidenceBundle) -> dict:
    plan = read_json(job.path / "plan.json")
    state = IterationState.load(job.path / "state.json")
    receipt = read_json(job.path / "receipt.json")
    result = receipt["result"]
    run_id = result["run_id"]
    if (state.iteration_id != job.run_id or state.evidence_ref != f"{job.task_id}/{job.run_id}"
            or state.status not in {"smoke-running", "smoke-verified"}
            or not state.runs_used == state.budget_runs == plan["budget_runs"] == 1
            or plan["command"] != "graph-c8" or plan["arguments"] != [] or plan["cell"] != GRAPH_CELL
            or plan["affinity"] != CPUSET or plan["stop_temperature_c"] != STOP_TEMPERATURE_C
            or plan["promotion"] != "none" or not plan["retries"] == result["retries"] == 0
            or result["correctness_passed"] is not True
            or not result["correctness_reference_sha"] == plan["expected_output_sha"] == GRAPH_OUTPUT_POPULATION_SHA):
        raise ContractError("smoke plan or checkpoint mismatch")
    base = EvidenceBundle(job.root, job.task_id, plan["reference_id"])
    reference = base.restore(require_baseline=True)["artifacts"]
    if base.digest(base.path / "index.json") != plan["reference_index_sha256"] or run_id == base.run_id:
        raise ContractError("invalid frozen reference")
    directory = job.path / run_id
    if not re.fullmatch(r"run-\d{8}T\d{6}Z-[a-f0-9]{8}", run_id) or directory.resolve() != directory:
        raise ContractError("invalid worker run ID")
    metrics = load_graph_baseline(directory)
    pre = read_json(directory / "preflight.json")
    post = read_json(directory / "provenance.json")
    if (result != read_json(directory / "result.json") or post["remote_dir"] != receipt["evidence_dir"]
            or pre["host"] != plan["host"] or not pre["boot_id"] == plan["boot_id"] == post["boot_id"]
            or not plan["kernel_events_before"] == post["kernel_events_after"] == 0
            or not all(post[k] is True for k in ("idle", "lease_released", "port_free"))
            or post["docker_status"] != ["exited", CPUSET, metrics["container"]]):
        raise ContractError("inconsistent host or cleanup evidence")
    check_guard(pre["health"], pre["temperature_c"], frozenset(pre["actual_cpus"]))
    health = check_samples(_rows(directory / "npu.json"), _rows(directory / "monitor.json"))
    rows = sorted(_rows(directory / "cell/requests.json"), key=lambda row: row["seq"])
    if [row["seq"] for row in rows] != list(range(GRAPH_CELL["requests"])):
        raise ContractError("invalid request population")
    audit = read_json(directory / "audit.json")
    verify_graph_outputs(audit)
    observed = {"outputs": [row["ids_sha256"] for row in rows]}
    gate = correctness_gate(reference["audit.json"], observed, {"outputs": 0})
    if not gate["passed"] or observed["outputs"] != audit["outputs"]:
        raise ContractError("smoke output mismatch")
    return dict(schema_version=SCHEMA_VERSION, decision_id=job.run_id, run_ids=[base.run_id, run_id],
                verdict="smoke-verified", promotion="none", performance_claim=False, health=health,
                correctness=dict(gate, matched_sequences=len(rows)), metrics=metrics,
                reason="Frozen baseline replay only; no candidate or paired confirmation.")


def seal_smoke(job: EvidenceBundle) -> dict:
    decision = review_smoke(job)
    validate_record(decision, "decision")
    baseline_id = decision["run_ids"][0]
    base = EvidenceBundle(job.root, job.task_id, baseline_id).restore(require_baseline=True)["index"]
    checkpoint = job.path / "state.json"
    state = IterationState.load(checkpoint)
    state.transition("smoke-verified", decision["reason"])
    job.write_json("decision.json", decision)
    state.save(checkpoint)
    job.seal(target_id=base["target_id"], candidate_id=base["candidate_id"], status="smoke",
             baseline_run_id=baseline_id, reason=decision["reason"])
    return replay_smoke(job)


def replay_smoke(job: EvidenceBundle) -> dict:
    saved = job.restore()
    index, artifacts = saved["index"], saved["artifacts"]
    if (index["status"] != "smoke" or artifacts["state.json"]["status"] != "smoke-verified"
            or index["baseline_run_id"] != artifacts["plan.json"]["reference_id"]
            or artifacts["decision.json"] != review_smoke(job)):
        raise ContractError("smoke verdict does not reproduce")
    return artifacts["decision.json"]
