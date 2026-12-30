"""Versioned records and validation shared by the RSI controller."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
PROTECTED_PATHS = (
    "experiments/ascend910b/rsi/",
    "experiments/ascend910b/benchmark.py",
    "experiments/ascend910b/audit_run.py",
    "experiments/ascend910b/profile_summarize.py",
    "experiments/ascend910b/inputs/",
    "experiments/ascend910b/frozen/",
    "openspec/changes/",
)


class ContractError(ValueError):
    pass


def _required(record: dict[str, Any], fields: tuple[str, ...], kind: str) -> None:
    missing = [field for field in fields if record.get(field) in (None, "")]
    if missing:
        raise ContractError(f"{kind} missing required fields: {', '.join(missing)}")
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ContractError(f"unsupported {kind} schema_version")


def validate_target(record: dict[str, Any]) -> dict[str, Any]:
    _required(record, ("schema_version", "target_id", "architecture", "framework", "model_id"), "target")
    if record["architecture"] != "910B4":
        raise ContractError("formal target must identify architecture 910B4")
    return record


def validate_candidate(record: dict[str, Any], allowed_paths: list[str]) -> dict[str, Any]:
    _required(record, ("schema_version", "candidate_id", "hypothesis", "expected_metrics", "validation_plan", "files"), "candidate")
    if not isinstance(record["files"], list) or not record["files"]:
        raise ContractError("candidate must name files")
    for path in record["files"]:
        if (not isinstance(path, str) or not path or ":" in path or "\\" in path
                or any(not part or part.endswith((".", " ")) for part in path.split("/"))):
            raise ContractError("unsafe candidate path")
        normalized = str(PurePosixPath(path))
        if any(normalized.casefold() == protected.rstrip("/").casefold()
               or normalized.casefold().startswith(protected.casefold()) for protected in PROTECTED_PATHS):
            raise ContractError(f"candidate touches protected path: {path}")
        if not any(normalized == allowed.rstrip("/") or normalized.startswith(allowed.rstrip("/") + "/")
                   for allowed in allowed_paths):
            raise ContractError(f"candidate path is outside allowlist: {path}")
    return record


def validate_record(record: dict[str, Any], kind: str) -> dict[str, Any]:
    fields = {
        "run": ("schema_version", "run_id", "target_id", "candidate_id", "status", "evidence_dir"),
        "decision": ("schema_version", "decision_id", "run_ids", "verdict", "reason"),
        "knowledge": ("schema_version", "knowledge_id", "status", "claim", "applicability", "evidence_refs"),
    }
    if kind not in fields:
        raise ContractError(f"unknown record kind: {kind}")
    _required(record, fields[kind], kind)
    return record


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def protected_asset_hashes(paths: list[str], root: str) -> dict[str, str]:
    import pathlib

    base = pathlib.Path(root).resolve()
    result = {}
    for relative in paths:
        path = (base / relative).resolve()
        if base not in path.parents and path != base:
            raise ContractError(f"path escapes project root: {relative}")
        if not path.is_file():
            raise ContractError(f"protected asset missing: {relative}")
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def validate_protected_hashes(before: dict[str, str], after: dict[str, str]) -> None:
    changed = [path for path, digest in before.items() if after.get(path) != digest]
    if changed:
        raise ContractError(f"protected assets changed: {', '.join(changed)}")


def stable_id(prefix: str, *parts: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9-]*", prefix):
        raise ContractError("invalid id prefix")
    return f"{prefix}-{canonical_digest(parts)[:12]}"
