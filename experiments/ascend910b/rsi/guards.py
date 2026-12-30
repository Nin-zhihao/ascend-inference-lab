"""Pure guardrail checks used by dry-run and, later, a trusted worker."""

from __future__ import annotations

from dataclasses import dataclass

from .worker_remote import (EXPECTED_CPUS as EXPECTED_CPUS, STOP_TEMPERATURE_C as STOP_TEMPERATURE_C,
                            StopRun, check_guard, validate_fingerprint as validate_fingerprint)


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    stop_reason: str | None


def check_device(health: str, temperature_c: float, actual_cpus: set[int] | frozenset[int]) -> GuardResult:
    try:
        check_guard(health, temperature_c, frozenset(actual_cpus))
    except StopRun as error:
        return GuardResult(False, str(error))
    return GuardResult(True, None)


def require_service_identity(baseline: dict, candidate: dict) -> None:
    keys = ("framework", "mode", "model_id", "target_id", "contract_digest")
    drift = [key for key in keys if not isinstance(baseline.get(key), str) or not baseline[key].strip()
             or baseline[key] != candidate.get(key)]
    if baseline.get("source_schema") != candidate.get("source_schema"):
        drift.append("source_schema")
    if drift:
        raise ValueError(f"service runs are not comparable: {', '.join(drift)}")
