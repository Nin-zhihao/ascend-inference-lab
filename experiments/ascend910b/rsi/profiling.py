"""Bind phase-level profiler exports and explicit runtime counters to a single capture."""

import math
from pathlib import Path

from .adapters import profile_reference, read_json
from .contracts import ContractError
from .diagnostics import diagnose
from .evidence import EvidenceBundle


def profile_phase(summary_path: Path, trace: Path, phase: str, *, runtime: Path | None = None) -> dict:
    root = summary_path.parent.resolve()
    if phase not in {"prefill", "decode"} or not trace.resolve().is_relative_to(root):
        raise ContractError("unlinked profile phase or trace")
    run_id = root.name
    digest = EvidenceBundle.digest(trace)
    summary = read_json(summary_path)
    counters, refs = {}, {}
    source = f"{run_id}/{summary_path.name}"

    def record(key, value, ref):
        if key in counters or (key.endswith(("_count", "_bytes")) and (type(value) is not int or value < 0)):
            raise ContractError(f"conflicting or invalid profile counter: {key}")
        counters[key], refs[key] = value, ref

    if "trace_sha" in summary:
        if summary["trace_sha"] != digest:
            raise ContractError("profile trace digest mismatch")
        try:
            window = summary["summary"][phase]
            groups, wall = window["groups"], window["wall_ms"]
            if not isinstance(groups, dict) or not math.isfinite(wall) or wall <= 0:
                raise ContractError("invalid phase window")
            for name, key in (("host_acl_sync", "host_wait_count"), ("host_acl_memcpy", "acl_memcpy_count")):
                if name not in groups:
                    continue
                ref = f"{source}#/summary/{phase}/groups/{name}"
                record(key, groups[name]["intersecting_events"], ref)
                if name == "host_acl_sync":
                    fraction = groups[name]["union_ms"] / wall
                    if not 0 <= fraction <= 1:
                        raise ContractError("invalid host wait interval union")
                    record("host_wait_fraction", fraction, ref)
        except (KeyError, TypeError) as error:
            raise ContractError("missing phase or invalid ACL group") from error
        pointer = f"#/summary/{phase}"
    else:
        profile_reference(summary, source)
        if summary["trace_files"] != [trace.resolve().relative_to(root).as_posix()]:
            raise ContractError("cannot attribute aggregate to one trace")
        tag = f"strata::{phase}"
        tags = summary.get("cpu_stage_tags_by_phase", {}).get(tag)
        if not isinstance(tags, dict):
            raise ContractError("missing phase annotations")
        pointer = f"#/cpu_stage_tags_by_phase/{tag}"
        # Inclusive tag totals can overlap. Never use them as a wall-time fraction.
        for key in ("graph_capture", "graph_replay", "graph_fallback", "acl", "metadata_transfer", "host_wait"):
            name = f"strata::{key}"
            if name in tags:
                record(key + "_count", tags[name].get("calls"), f"{source}{pointer}/{name}")

    if runtime is not None:
        extra = read_json(runtime)
        if (runtime.resolve().parent != root or extra.get("run_id") != run_id or extra.get("phase") != phase
                or extra.get("trace_sha") != digest or not isinstance(extra.get("counters"), dict)):
            raise ContractError("runtime counters belong to a different capture")
        for key, value in extra["counters"].items():
            if key not in {"graph_capture_count", "graph_replay_count", "graph_fallback_count", "acl_count",
                           "host_wait_count", "metadata_transfer_count", "metadata_transfer_bytes"}:
                raise ContractError(f"unsupported runtime counter: {key}")
            record(key, value, f"{run_id}/{runtime.name}#/counters/{key}")
    timeline = f"{run_id}/{trace.resolve().relative_to(root).as_posix()}"
    diagnosis = diagnose(counters, timeline, run_id=run_id, phase=phase, counter_refs=refs)
    return dict(run_id=run_id, phase=phase, trace_sha=digest, timeline=timeline, summary_ref=source + pointer,
                observations=counters, counter_refs=refs, diagnosis=diagnosis, performance_claim=False)
