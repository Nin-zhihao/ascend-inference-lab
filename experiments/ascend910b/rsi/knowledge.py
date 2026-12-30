"""Applicability-aware filtering for verified and negative optimization knowledge."""

from __future__ import annotations

from typing import Any

from .contracts import ContractError, validate_record

KNOWLEDGE_STATES = {"verified", "disproven", "unverified"}
IDENTITY_FIELDS = ("architecture", "framework", "mode", "model_id", "stack_digest")


def filter_knowledge(records: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    result = {state: [] for state in sorted(KNOWLEDGE_STATES)}
    for record in records:
        validate_record(record, "knowledge")
        state = record["status"]
        if state not in KNOWLEDGE_STATES:
            raise ContractError(f"unknown knowledge state: {state}")
        applicability = record["applicability"]
        if any(not target.get(key) or applicability.get(key) != target[key] for key in IDENTITY_FIELDS):
            continue
        if applicability.get("workload_digest") != target.get("workload_digest"):
            continue
        result[state].append(record)
    return result


def agent_context(records: list[dict[str, Any]], target: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    filtered = filter_knowledge(records, target)
    return {"verified": filtered["verified"], "disproven": filtered["disproven"], "unverified": filtered["unverified"]}


def provider_knowledge(records: list[dict], target: dict) -> dict:
    if not isinstance(records, list):
        raise ContractError("expected original knowledge records, not preclassified claims")
    grouped = agent_context(records, target)
    references = []
    for record in records:
        refs = record["evidence_refs"]
        if not isinstance(refs, list) or not refs or not all(isinstance(ref, str) and ref.strip() for ref in refs):
            raise ContractError("knowledge source is required")
        architecture = record["applicability"].get("architecture")
        if architecture in {"910C", "950"}:
            references.append(dict(knowledge_id=record["knowledge_id"], architecture=architecture,
                                   claim=record["claim"], evidence_refs=refs, status="reference-only"))
    if grouped["verified"] and not target.get("workload_digest"):
        raise ContractError("verified provider context requires frozen workload identity")
    return {**grouped, "reference_only": references}
