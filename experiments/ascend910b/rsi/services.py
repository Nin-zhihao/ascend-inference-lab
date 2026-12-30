"""Independent service adapters sharing metrics without mixing run identities."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .adapters import load_audit_report, normalize_benchmark, normalize_freeze_manifest, read_json
from .contracts import ContractError, SCHEMA_VERSION, canonical_digest
from .worker_remote import (CPUSET, GRAPH_IMAGE, GRAPH_RUNTIME, W8_AUDIT_SHA, W8_CHECKPOINT_SHA,
                            W8_CLIENT_SHA, W8_DATA_SHA, StopRun, server_command, validate_fingerprint,
                            verify_graph_manifest)


def load_sglang_cell(directory: Path, mode: str) -> dict:
    """Read w8_service_cell output. Committed IDs and non-empty SSE text are distinct clocks."""
    manifest = read_json(directory / "manifest.json")
    summary = read_json(directory / "summary.json")
    if manifest.get("client_sha") != W8_CLIENT_SHA or manifest.get("source_sha") != W8_DATA_SHA:
        raise ContractError("unregistered SGLang client or workload")
    if mode not in {"graph", "eager"} or manifest.get("scope") not in {"formal", "quick"}:
        raise ContractError("unsupported SGLang mode or scope")
    try:
        cell = manifest["cell"]
        attempted, valid = summary["attempted"], summary["ok"]
        wall, throughput = summary["wall_s"], summary["committed_tok_s"]
        observed = summary["observed"]
        steps, graph_steps = observed["steps"], observed["graph_steps"]
        counts = observed["decode_rows"]
        durations = {key: {"p95": summary["p95"][source]} for key, source in
                     (("ttft_s", "ttft"), ("tpot_ms", "tpot_ms"), ("e2e_s", "e2e"))}
        workload = {key: manifest[key] for key in ("population_sha", "input_sha", "image", "container", "domain")}
        required = [cell[name] for name in ("concurrency", "output_tokens", "input_tokens", "requests")]
    except (KeyError, TypeError) as error:
        raise ContractError(f"incomparable SGLang field: {error}") from error
    if (not all(type(n) is int and n > 0 for n in required) or cell["output_tokens"] < 2
            or type(attempted) is not int or type(valid) is not int or not 0 < valid <= attempted
            or attempted != cell["requests"] or not all(workload.values())):
        raise ContractError("inconsistent SGLang workload or request counts")
    if (not all(type(v) in (float, int) and math.isfinite(v) and v >= 0
                for v in [wall, throughput, *(entry["p95"] for entry in durations.values())])
            or wall <= 0 or not math.isclose(throughput, valid * cell["output_tokens"] / wall)):
        raise ContractError("incomparable SGLang timings or committed throughput")
    if (type(steps) is not int or steps < 1 or type(graph_steps) is not int
            or graph_steps != (steps if mode == "graph" else 0) or not isinstance(counts, dict)
            or not all(type(n) is int and n > 0 for n in counts.values()) or sum(counts.values()) != steps
            or str(cell["concurrency"]) not in counts or summary.get("full_concurrency_seen") is not True):
        raise ContractError("incomparable SGLang concurrency or execution mode")
    return dict(schema_version=SCHEMA_VERSION, source_schema="sglang.w8_service_cell/v1", framework="sglang",
                mode=mode, scope=manifest["scope"], cell=cell, **workload, attempted=attempted, valid=valid,
                failed=attempted - valid, passed=attempted == valid, wall_s=wall, output_tokens_s=throughput,
                metrics=durations, observed=observed, client_sha=W8_CLIENT_SHA, source_sha=W8_DATA_SHA)


def load_graph_baseline(directory: Path) -> dict:
    """Reconcile one stopped Graph C8 worker with its harness and stream audit."""
    result = read_json(directory / "result.json")
    preflight = read_json(directory / "preflight.json")
    container = read_json(directory / "container.json")
    audit = read_json(directory / "audit.json")
    manifest = read_json(directory / "cell/manifest.json")
    try:
        validate_fingerprint(GRAPH_RUNTIME, read_json(directory / "fingerprint.json"))
        verify_graph_manifest(manifest)
    except (StopRun, ValueError) as error:
        raise ContractError(str(error)) from error
    metrics = load_sglang_cell(directory / "cell", "graph")
    frozen = dict(checkpoint_sha=W8_CHECKPOINT_SHA, audit_sha=W8_AUDIT_SHA, image=GRAPH_IMAGE,
                  client_sha=metrics["client_sha"], source_sha=metrics["source_sha"],
                  input_sha256=metrics["input_sha"], affinity=CPUSET)
    if any(preflight.get(k) != v for k, v in frozen.items()):
        raise ContractError("Graph preflight does not match frozen assets")
    if (result.get("run_id") != directory.name or result.get("status") != "graph_c8_audited"
            or result.get("human_recovery_required") is not False or result.get("performance_claim") is not False
            or result.get("client_affinity") != CPUSET or result.get("container_cpuset") != CPUSET
            or result.get("process_allowed_cpus") != CPUSET or result.get("cell") != metrics["cell"]
            or not result.get("container") or container.get("name") != result["container"]
            or container.get("state") != "exited" or container.get("image") != GRAPH_IMAGE
            or manifest.get("cmd") != ["-lc", server_command(True)]):
        raise ContractError("incomplete Graph worker or mismatched service identity")
    p95 = {src: metrics["metrics"][key]["p95"] for src, key in
           (("ttft", "ttft_s"), ("tpot_ms", "tpot_ms"), ("e2e", "e2e_s"))}
    outputs = audit.get("outputs")
    if (not metrics["passed"] or audit.get("full") is not True or audit.get("shape") != metrics["observed"]
            or audit.get("seal") != [metrics["population_sha"], metrics["input_sha"], metrics["client_sha"]]
            or audit.get("p95") != p95 or audit.get("committed_tok_s") != metrics["output_tokens_s"]
            or not isinstance(outputs, list) or len(outputs) != metrics["valid"]
            or not all(isinstance(d, str) and len(d) == 64 for d in outputs)
            or hashlib.sha256("".join(outputs).encode()).hexdigest() != audit.get("output_population_sha")
            or audit["output_population_sha"] != result.get("output_population_sha")):
        raise ContractError("Graph stream audit does not match the measured cell")
    return dict(metrics, run_id=directory.name, performance_claim=False,
                output_population_sha=audit["output_population_sha"])


def service_metric(record: dict, name: str, stat: str | None = None) -> float | int:
    """Select only statistics supported by the original service clock."""
    try:
        if name in {"ttft_s", "tpot_ms", "e2e_s"} and stat in {"mean", "p50", "p95", "p99"}:
            value = record["metrics"][name][stat]
        elif name in {"wall_s", "output_tokens_s", "failed", "valid", "attempted"} and stat is None:
            value = record[name]
        else:
            raise KeyError(name)
    except (KeyError, TypeError) as error:
        raise ContractError(f"incomparable metric: {name}.{stat}") from error
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ContractError(f"incomparable metric: {name}.{stat}")
    return value


def normalize_sglang(summary: dict[str, Any], mode: str) -> dict[str, Any]:
    return normalize_benchmark(summary, "sglang", mode)


def normalize_vllm_ascend(summary: dict[str, Any], mode: str) -> dict[str, Any]:
    return normalize_benchmark(summary, "vllm-ascend", mode)


def load_vllm_probe(directory: Path, *, reference_sha: str | None = None,
                    health_http: int | None = None) -> dict:
    """Read a vLLM benchmark probe. A configured graph is not proof of graph replay."""
    from benchmark import summarize

    manifest = read_json(directory / "manifest.json")
    try:
        freeze = normalize_freeze_manifest(manifest["frozen"])
        launch = freeze["engine_launch"]
        cmd, args = launch["command"], manifest["arguments"]
        model = cmd[cmd.index("--served-model-name") + 1]
        if (cmd[:2] != ["vllm", "serve"] or cmd[cmd.index("--quantization") + 1] != "ascend"
                or model != args["model"] or manifest["input_sha256"] != freeze["input_sha256"]):
            raise ContractError("vLLM launch or workload mismatch")
        mode = "eager" if "--enforce-eager" in cmd else "graph"
        if mode == "graph":
            config = json.loads(cmd[cmd.index("--compilation-config") + 1])
            if config["cudagraph_mode"] != "FULL_AND_PIECEWISE":
                raise ContractError("unsupported graph configuration")
        summary = read_json(directory / "summary.json")
        metrics = normalize_vllm_ascend(summary, mode)
        audit = load_audit_report(directory / "audit.json", "vllm-ascend", mode)
        rows = sorted((json.loads(line) for line in (directory / "requests.jsonl").read_bytes().splitlines()),
                      key=lambda row: row["sequence"])
        if ([r["sequence"] for r in rows] != list(range(args["requests"]))
                or summarize(rows, freeze["input_tokens"], args["output_tokens"]) != summary
                or audit["input_sha256_verified"] != freeze["input_sha256"] or audit["rows"] != len(rows)
                or any(audit[k] != metrics[k] for k in ("valid", "wall_s", "output_tokens_s"))):
            raise ContractError("vLLM audit or request mismatch")
        texts = []
        for row in rows:
            chunks = []
            for event in row["events"]:
                data = event["data"]
                if data == "[DONE]":
                    continue
                if data.get("model", model) != model:
                    raise ContractError("vLLM response model mismatch")
                chunks.extend(c["text"] for c in data.get("choices", []))
            texts.append("".join(chunks))
    except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
        raise ContractError(f"incomparable vLLM probe: {error}") from error
    digest = canonical_digest(texts)
    correct = None if reference_sha is None else metrics["passed"] and all(texts) and digest == reference_sha
    contract = canonical_digest([cmd, launch.get("env"), freeze["input_sha256"], args["requests"],
                                 args["concurrency"], args["output_tokens"], manifest["script_sha256"]])
    return dict(metrics, model_id=model, contract_digest=contract, clock="nonempty-sse-text",
                health_ok=None if health_http is None else health_http == 200,
                output_sha256=digest, text_correct=correct, input_sha256=freeze["input_sha256"],
                scope="probe", performance_claim=False)
