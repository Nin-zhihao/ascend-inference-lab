"""Narrow CANNBot provider boundary; no arbitrary execution capability."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable, Protocol

from .contracts import ContractError, canonical_digest, validate_candidate
from .evidence import EvidenceBundle, redact
from .knowledge import provider_knowledge
from .probe_cannbot import inventory


@dataclass(frozen=True)
class ProviderStatus:
    state: str
    provider: str
    version: str | None
    detail: str


class CandidateProvider(Protocol):
    def probe(self, architecture: str) -> ProviderStatus: ...

    def propose(self, context: dict) -> dict: ...


class UnconfiguredCANNBot:
    def probe(self, architecture: str) -> ProviderStatus:
        return ProviderStatus("unavailable", "cannbot", None,
                              f"No CANNBot runtime endpoint configured; target architecture={architecture}.")

    def propose(self, context: dict) -> dict:
        raise RuntimeError("CANNBot provider is not configured")


class CANNBotProvider:
    """RSI v1 boundary for a trusted workflow host, not a CANNBot network protocol."""

    def __init__(self, root: Path, workflow: str, revision: str, cann: str,
                 invoke: Callable[[dict, float], dict] | None = None, timeout_s: float = 30):
        if not 0 < timeout_s <= 300:
            raise ValueError("invalid provider timeout")
        self.root, self.workflow, self.revision = root, workflow, revision
        self.cann, self.invoke, self.timeout_s = cann, invoke, timeout_s

    def _call(self, action: str, context: dict | None = None) -> dict:
        if self.invoke is None:
            raise RuntimeError("no workflow host")
        request = dict(schema_version=1, action=action, workflow=self.workflow, revision=self.revision,
                       architecture="910B4", cann=self.cann, context=context)
        reply = self.invoke(json.loads(json.dumps(request)), self.timeout_s)
        if not isinstance(reply, dict) or any(reply.get(k) != request[k] for k in
                                              ("schema_version", "workflow", "revision", "architecture", "cann")):
            raise ContractError("provider identity mismatch")
        return reply

    def probe(self, architecture: str) -> ProviderStatus:
        def status(state: str, detail: str) -> ProviderStatus:
            return ProviderStatus(state, "cannbot", self.revision, detail)

        if architecture != "910B4":
            return status("unsupported-architecture", "only the 910B4 target is registered")
        try:
            revision = inventory(self.root)["workflows"].get(self.workflow)
            if not revision or revision != self.revision or self.invoke is None:
                return status("unavailable", "no matching workflow and approved host")
            state = self._call("probe").get("state")
            if state in ("supported", "unsupported-architecture", "unsupported-stack", "timeout", "unavailable"):
                return status(state, self.workflow)
            return status("unavailable", "unknown provider response")
        except TimeoutError:
            return status("timeout", "workflow host timed out")
        except (OSError, ValueError, RuntimeError):
            return status("unavailable", "workflow inventory or host failure")

    def propose(self, context: dict, *, bundle: EvidenceBundle | None = None) -> dict:
        target = context["target"]
        if target.get("container_cann") != self.cann or self.probe(target["architecture"]).state != "supported":
            raise ContractError("CANNBot is not supported for this target")
        fields = ("target", "observations", "allowed_paths", "layer", "current_diff")
        bounded = redact({**{key: context[key] for key in fields},
                          "knowledge": provider_knowledge(context["knowledge"], target)})
        digest = canonical_digest(bounded)
        identity = dict(provider="cannbot", provider_version=self.revision, workflow=self.workflow,
                        context_digest=digest, adapter_version=1)
        if bundle is not None:
            bundle.write_json("provider/context.json", {**identity, "context": bounded})
        reply = self._call("propose", bounded)
        proposal = reply.get("proposal")
        if reply.get("state") != "supported" or not isinstance(proposal, dict):
            raise ContractError("no supported proposal")
        required = {"schema_version", "candidate_id", "hypothesis", "expected_metrics", "validation_plan",
                    "files", "risk", "evidence_refs"}
        if set(proposal) != required or not all(proposal.values()):
            raise ContractError("expected a plan-only proposal")
        validate_candidate(proposal, bounded["allowed_paths"])
        result = {**proposal, **identity}
        if bundle is not None:
            bundle.write_json("candidate.json", result)
        return result


class FixtureProvider:
    def __init__(self, proposal: dict, version: str = "fixture-v1"):
        self.proposal = proposal
        self.version = version

    def probe(self, architecture: str) -> ProviderStatus:
        state = "supported" if architecture == "910B4" else "unsupported-architecture"
        return ProviderStatus(state, "fixture", self.version, "local fixture provider")

    def propose(self, context: dict) -> dict:
        return {**self.proposal, "provider": "fixture", "provider_version": self.version,
                "context_digest": context.get("context_digest")}
