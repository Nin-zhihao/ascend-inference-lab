"""Persistable iteration state and deterministic paired-run adjudication."""

from __future__ import annotations

import json
import math
import os
import pathlib
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass


TRANSITIONS = {
    "created": {"preflighted"},
    "preflighted": {"baseline-ready"},
    "baseline-ready": {"profiled", "smoke-running"},
    "smoke-running": {"smoke-verified", "correctness-failed"},
    "smoke-verified": set(),
    "profiled": {"diagnosed"},
    "diagnosed": {"candidate-ready", "cancelled", "protection-stop"},
    "candidate-ready": {"build-passed", "build-failed", "cancelled", "protection-stop"},
    "build-passed": {"correctness-passed", "correctness-failed", "cancelled", "protection-stop"},
    "correctness-passed": {"measuring", "cancelled", "protection-stop"},
    "measuring": {"device-run-complete"},
    "device-run-complete": {"adjudicated"},
    "adjudicated": {"promoted-for-review", "rejected"},
    "build-failed": set(), "correctness-failed": set(), "budget-exhausted": set(),
    "protection-stop": set(), "cancelled": set(), "promoted-for-review": set(), "rejected": set(),
}
STOPS = {"cancelled", "protection-stop", "budget-exhausted", "missing-evidence", "no-progress", "interrupted"}
RUN_STATES = {"measuring", "smoke-running"}
for allowed in TRANSITIONS.values():
    if allowed:
        allowed.update(STOPS)


@dataclass
class IterationState:
    iteration_id: str
    status: str = "created"
    budget_runs: int = 0
    runs_used: int = 0
    stop_reason: str | None = None
    history: list[str] | None = None
    deadline_epoch: float | None = None
    evidence_ref: str | None = None
    pending_run: str | None = None

    def __post_init__(self):
        if (not self.iteration_id or any(type(x) is not int for x in (self.budget_runs, self.runs_used))
                or not 0 <= self.runs_used <= self.budget_runs or self.deadline_epoch is not None and
                (type(self.deadline_epoch) not in (int, float) or not math.isfinite(self.deadline_epoch))):
            raise ValueError("invalid iteration identity or budget")
        previous = "created"
        for step in self.history or []:
            if step not in TRANSITIONS.get(previous, set()):
                raise ValueError("invalid saved history")
            previous = step
        if previous != self.status or (self.pending_run and self.status not in RUN_STATES):
            raise ValueError("invalid checkpoint state")
        if not TRANSITIONS.get(self.status) and not self.stop_reason:
            raise ValueError("missing terminal reason")

    def transition(self, status: str, reason: str | None = None) -> None:
        if status not in TRANSITIONS.get(self.status, set()) or self.pending_run and status not in STOPS:
            raise ValueError(f"invalid transition: {self.status} -> {status}")
        if self.deadline_epoch is not None and status not in STOPS and time.time() >= self.deadline_epoch:
            self.transition("budget-exhausted", "wall time exhausted")
            raise RuntimeError(self.stop_reason)
        if status in STOPS:
            self.pending_run = None
        self.status = status
        if self.history is None:
            self.history = []
        self.history.append(status)
        self.stop_reason = reason or (status if not TRANSITIONS.get(status) else None)

    def consume_run(self) -> None:
        if self.status not in RUN_STATES or self.pending_run:
            raise ValueError("measurement not admitted")
        if self.deadline_epoch is not None and time.time() >= self.deadline_epoch:
            self.transition("budget-exhausted", "wall time exhausted")
            raise RuntimeError(self.stop_reason)
        if self.runs_used >= self.budget_runs or self.status == "smoke-running" and self.runs_used:
            self.transition("budget-exhausted", "run budget exhausted")
            raise RuntimeError("run budget exhausted")
        self.runs_used += 1

    def save(self, path: str | pathlib.Path) -> None:
        target = pathlib.Path(path)
        with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False, encoding="utf-8") as stream:
            json.dump(asdict(self), stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, target)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "IterationState":
        state = cls(**json.loads(pathlib.Path(path).read_text(encoding="utf-8")))
        if state.pending_run:
            state.transition("interrupted", f"manual review required: {state.pending_run}")
        return state

    def dispatch(self, path: pathlib.Path, run_id: str, invoke) -> dict:
        """Checkpoint the reservation before calling a trusted one-shot runner."""
        if not run_id or self.pending_run or self.status not in RUN_STATES:
            raise ValueError("run not admitted")
        self.evidence_ref = run_id
        try:
            self.consume_run()
            self.pending_run = run_id
            self.save(path)
            result = invoke()
            self.pending_run = None
            if result.get("status") != "ok":
                self.transition("protection-stop", result.get("reason") or "runner stopped")
                raise RuntimeError(self.stop_reason)
            return result
        except KeyboardInterrupt:
            self.transition("cancelled", "user cancellation")
            raise
        except Exception as error:
            if self.status in RUN_STATES:
                self.transition("interrupted", type(error).__name__)
            raise
        finally:
            self.save(path)


def adjudicate_paired(
    baseline: dict[str, list[float]], candidate: dict[str, list[float]],
    primary_metric: str, min_gain: float, noise_fraction: float,
    max_regression: float,
) -> dict:
    if set(baseline) != set(candidate) or not baseline:
        raise ValueError("paired scenarios must match exactly")
    if primary_metric not in baseline:
        raise ValueError(f"missing primary metric: {primary_metric}")
    deltas = {}
    regressions = []
    for scenario in sorted(baseline):
        left, right = baseline[scenario], candidate[scenario]
        if len(left) != len(right) or not left:
            raise ValueError(f"unpaired samples in scenario {scenario}")
        b, c = statistics.median(left), statistics.median(right)
        if b <= 0:
            raise ValueError(f"baseline metric must be positive: {scenario}")
        improvement = (b - c) / b
        deltas[scenario] = {"baseline_median": b, "candidate_median": c, "improvement": improvement}
        if improvement < -max_regression:
            regressions.append(scenario)
    primary = deltas[primary_metric]["improvement"]
    passed = primary >= min_gain and primary > noise_fraction and not regressions
    reason = "stable improvement with no scenario regression" if passed else "; ".join(
        part for part in (
            "primary gain below threshold" if primary < min_gain else "",
            "gain within noise threshold" if primary <= noise_fraction else "",
            f"scenario regression: {', '.join(regressions)}" if regressions else "",
        ) if part
    )
    # Legacy latency-only fixtures lack independent confirmation and cannot authorize review.
    return {"verdict": "screen-only" if passed else "rejected", "reason": reason, "deltas": deltas,
            "promotion": "none"}
