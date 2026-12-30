"""Append-only evidence bundles with conservative secret redaction."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any

from .contracts import ContractError, SCHEMA_VERSION, validate_record

SECRET_KEY = re.compile(r"token|password|passwd|secret|private.?key|credential|authorization|api.?key|cookie|ssh", re.I)
TOKEN_FIELDS = {"input_tokens", "output_tokens", "output_tokens_s", "output_token_count", "token_ids",
                "input_ids", "output_ids", "prompt_tokens", "completion_tokens", "total_tokens", "max_tokens"}
AUTH = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")
ASSIGNMENT = re.compile(r"(?i)\b([\w-]*(?:password|passwd|token|secret|api.?key|credential))\s*[:=]\s*"
                        r'''(?:"[^"]*"|'[^']*'|[^\s&,;]+)''')
MASK = "[REDACTED]"


def _safe_id(value: str) -> None:
    if (not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", value)
            or value.endswith(".") or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", value.split(".")[0])):
        raise ContractError("unsafe evidence path component")


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError("evidence keys must be strings")
            if key in TOKEN_FIELDS and (type(item) in (float, int) or
                                        isinstance(item, list) and all(type(i) is int for i in item)):
                result[key] = item
            elif SECRET_KEY.search(key) or key.lower() in {"env", "environment", "environ"}:
                result[key] = MASK
            else:
                result[key] = redact(item)
        return result
    if isinstance(value, (list, tuple)):
        result = []
        hide_next = False
        for item in value:
            result.append(MASK if hide_next else redact(item))
            hide_next = (isinstance(item, str) and item.startswith("-") and "=" not in item
                         and SECRET_KEY.search(item) is not None and item not in {"--output-tokens", "--max-tokens"})
        return result
    if isinstance(value, str):
        if re.search(r"-----BEGIN [^-]*PRIVATE KEY-----|://[^/\s]+@", value, re.I):
            return MASK
        return ASSIGNMENT.sub(r"\1=[REDACTED]", AUTH.sub(r"\1 [REDACTED]", value))
    return value


class EvidenceBundle:
    def __init__(self, root: str | pathlib.Path, task_id: str, run_id: str):
        _safe_id(task_id)
        _safe_id(run_id)
        self.root = pathlib.Path(root).resolve()
        self.task_id, self.run_id = task_id, run_id
        self.path = self.root / task_id / run_id

    def _target(self, name: str) -> pathlib.Path:
        for part in name.split("/"):
            _safe_id(part)
        target = self.path / name
        if target.resolve() != target or target.suffix != ".json":
            raise ContractError("evidence must be a local, non-linked JSON path")
        return target

    def write_json(self, name: str, value: Any) -> pathlib.Path:
        if name.casefold() == "index.json":
            raise ContractError("use seal to create the evidence index")
        if self._target("index.json").exists():
            raise FileExistsError("sealed evidence bundle")
        return self._write(name, value)

    def _write(self, name: str, value: Any) -> pathlib.Path:
        target = self._target(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(redact(value), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        with target.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        return target

    def seal(self, *, target_id: str, candidate_id: str, status: str, reason: str,
             baseline_run_id: str | None = None) -> pathlib.Path:
        if not reason.strip() or status not in {"baseline", "candidate", "rejected", "stopped", "smoke"}:
            raise ContractError("missing evidence outcome or reason")
        record = dict(schema_version=SCHEMA_VERSION, task_id=self.task_id, run_id=self.run_id,
                      target_id=target_id, candidate_id=candidate_id, status=status, reason=reason,
                      evidence_dir=f"{self.task_id}/{self.run_id}", baseline_run_id=baseline_run_id)
        validate_record(record, "run")
        self._check_baseline(record)
        self._target("index.json")
        names = sorted(p.relative_to(self.path).as_posix() for p in self.path.rglob("*.json"))
        if not names or "index.json" in names:
            raise ContractError("empty or already sealed bundle")
        record["artifacts"] = {name: self.digest(self._target(name)) for name in names}
        return self._write("index.json", record)

    def _check_baseline(self, record: dict) -> None:
        baseline = record["baseline_run_id"]
        if baseline is None:
            if record["status"] in {"candidate", "rejected", "smoke"}:
                raise ContractError("missing baseline reference")
            return
        if baseline == self.run_id or record["status"] == "baseline":
            raise ContractError("invalid baseline link")
        parent = EvidenceBundle(self.root, self.task_id, baseline).restore(require_baseline=True)["index"]
        if parent["target_id"] != record["target_id"]:
            raise ContractError("baseline target mismatch")

    def restore(self, *, require_baseline: bool = False) -> dict:
        index = json.loads(self._target("index.json").read_bytes())
        validate_record(index, "run")
        if (index["task_id"] != self.task_id or index["run_id"] != self.run_id or not index["artifacts"]
                or (require_baseline and index["status"] != "baseline")):
            raise ContractError("evidence index identity mismatch")
        self._check_baseline(index)
        artifacts = {}
        for name, digest in index["artifacts"].items():
            data = self._target(name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ContractError(f"evidence digest mismatch: {name}")
            artifacts[name] = json.loads(data)
        return {"index": index, "artifacts": artifacts}

    @staticmethod
    def digest(path: str | pathlib.Path) -> str:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
