"""Read-only normalizers for existing experiment outputs."""

from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Any

from .contracts import SCHEMA_VERSION, ContractError


def _digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_totals(record: dict[str, Any], total: str) -> None:
    if (type(record[total]) is not int or type(record["valid"]) is not int
            or not 0 <= record["valid"] <= record[total] or record[total] < 1
            or not _number(record["wall_s"]) or record["wall_s"] == 0
            or not _number(record["output_tokens_s"])):
        raise ContractError("incomparable counts, duration or throughput")


def read_json(path: str | pathlib.Path) -> dict[str, Any]:
    value = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError(f"expected JSON object: {path}")
    return value


def normalize_benchmark(summary: dict[str, Any], framework: str, mode: str) -> dict[str, Any]:
    required = ("attempted", "valid", "failed", "wall_s", "output_tokens_s", "passed", "metrics")
    missing = [key for key in required if key not in summary]
    if missing:
        raise ContractError(f"benchmark summary missing: {', '.join(missing)}")
    _check_totals(summary, "attempted")
    if (type(summary["failed"]) is not int or summary["failed"] != summary["attempted"] - summary["valid"]
            or summary["passed"] is not (summary["failed"] == 0)):
        raise ContractError("inconsistent benchmark status")
    metrics = summary["metrics"]
    for name in ("ttft_s", "tpot_ms", "e2e_s"):
        if not isinstance(metrics, dict) or not isinstance(metrics.get(name), dict):
            raise ContractError(f"benchmark metric is incomparable: {name}")
        for stat in ("mean", "p50", "p95", "p99"):
            value = metrics[name].get(stat)
            if stat not in metrics[name] or not (_number(value) or (value is None and not summary["valid"])):
                raise ContractError(f"benchmark metric is incomparable: {name}.{stat}")
    return {
        "schema_version": SCHEMA_VERSION,
        "framework": framework,
        "mode": mode,
        "attempted": int(summary["attempted"]),
        "valid": int(summary["valid"]),
        "failed": int(summary["failed"]),
        "wall_s": float(summary["wall_s"]),
        "output_tokens_s": float(summary["output_tokens_s"]),
        "passed": bool(summary["passed"]),
        "metrics": metrics,
        "source_schema": "ascend910b.benchmark.summary/v1",
    }


def load_benchmark_summary(path: str | pathlib.Path, framework: str, mode: str) -> dict[str, Any]:
    """Read the existing benchmark summary without invoking its runner."""
    return normalize_benchmark(read_json(path), framework, mode)


def normalize_audit(report: dict[str, Any], framework: str, mode: str) -> dict[str, Any]:
    if report.get("passed") is not True:
        raise ContractError("audit did not pass")
    required = ("rows", "valid", "wall_s", "output_tokens_s", "audit_sha256", "input_sha256_verified")
    missing = [key for key in required if key not in report]
    if missing:
        raise ContractError(f"audit report missing: {', '.join(missing)}")
    _check_totals(report, "rows")
    if not _digest(report["audit_sha256"]) or not _digest(report["input_sha256_verified"]):
        raise ContractError("invalid audit digest")
    return {
        "schema_version": SCHEMA_VERSION,
        "framework": framework,
        "mode": mode,
        "passed": True,
        "rows": int(report["rows"]),
        "valid": int(report["valid"]),
        "wall_s": float(report["wall_s"]),
        "output_tokens_s": float(report["output_tokens_s"]),
        "audit_sha256": report["audit_sha256"],
        "input_sha256_verified": report["input_sha256_verified"],
        "source_schema": "ascend910b.audit_run/report-v1",
    }


def load_audit_report(path: str | pathlib.Path, framework: str, mode: str) -> dict[str, Any]:
    """Read an independently generated audit report; never rerun the audit."""
    return normalize_audit(read_json(path), framework, mode)


def normalize_freeze_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    required = ("input_tokens", "input_sha256", "engine_launch")
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ContractError(f"freeze manifest missing: {', '.join(missing)}")
    if type(manifest["input_tokens"]) is not int or manifest["input_tokens"] < 1:
        raise ContractError("freeze input_tokens must be a positive integer")
    if not _digest(manifest["input_sha256"]):
        raise ContractError("freeze input_sha256 must be a SHA-256 hex digest")
    if not isinstance(manifest["engine_launch"], dict):
        raise ContractError("freeze engine_launch must be an object")
    return {
        "schema_version": SCHEMA_VERSION,
        "input_tokens": manifest["input_tokens"],
        "input_sha256": manifest["input_sha256"],
        "engine_launch": manifest["engine_launch"],
        "source_schema": "ascend910b.benchmark.freeze/v1",
    }


def load_freeze_manifest(path: str | pathlib.Path) -> dict[str, Any]:
    """Read the identity-bearing benchmark freeze manifest without changing it."""
    return normalize_freeze_manifest(read_json(path))


def profile_reference(profile: dict[str, Any], source_path: str) -> dict[str, Any]:
    required = ("trace_files", "cpu_stage_tags", "observed_memcpy_gmm_kernel_tags", "csv_headers_rows")
    missing = [key for key in required if key not in profile]
    if missing:
        raise ContractError(f"profile summary missing: {', '.join(missing)}")
    if (not isinstance(profile["trace_files"], list) or not profile["trace_files"]
            or not all(isinstance(path, str) and path for path in profile["trace_files"])
            or not all(isinstance(profile[key], dict) for key in required[1:])):
        raise ContractError("invalid profile traces or tags")
    return {
        "schema_version": SCHEMA_VERSION,
        "source_schema": "ascend910b.profile_summarize/v1",
        "source_path": source_path,
        "profile": profile,
    }


def load_profile_summary(path: str | pathlib.Path) -> dict[str, Any]:
    """Read the profile_summarize output and retain its source record verbatim."""
    return profile_reference(read_json(path), str(path))
