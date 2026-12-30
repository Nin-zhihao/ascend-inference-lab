from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rsi.adapters import normalize_benchmark
from rsi.contracts import (ContractError, protected_asset_hashes, validate_candidate,
                           validate_protected_hashes, validate_record, validate_target)
from rsi.diagnostics import diagnose
from rsi.evidence import EvidenceBundle
from rsi.gates import build_gate, correctness_gate
from rsi.guards import EXPECTED_CPUS, check_device, require_service_identity, validate_fingerprint
from rsi.iteration import IterationState, adjudicate_paired
from rsi.knowledge import agent_context
from rsi.lease import DeviceLease, LeaseBusy
from rsi.providers import FixtureProvider, UnconfiguredCANNBot
from rsi.runner import DryRunRunner
from rsi.services import normalize_sglang, normalize_vllm_ascend
from rsi.worker_remote import (EXPECTED_CPUS as WORKER_CPUS, FROZEN_RUNTIME, StopRun, check_guard,
                               parse_cpu_list, parse_npu_health, parse_npu_temperature)


class RSIContractsTests(unittest.TestCase):
    def test_remote_worker_parses_affinity_and_npu_guards(self):
        self.assertEqual(parse_cpu_list("0-7,12-31"), WORKER_CPUS)
        self.assertEqual(parse_npu_health("Health Status : OK"), "OK")
        self.assertEqual(parse_npu_temperature("Temperature (C) : 46"), 46.0)
        check_guard("OK", 46.0, WORKER_CPUS)
        with self.assertRaises(StopRun):
            check_guard("Alarm", 46.0, WORKER_CPUS)
        with self.assertRaises(StopRun):
            check_guard("OK", 100.0, WORKER_CPUS)
        with self.assertRaises(StopRun):
            check_guard("OK", 46.0, frozenset(range(32)))
        with self.assertRaises(ValueError):
            parse_cpu_list("8-7")

    def test_target_rejects_missing_field_and_wrong_architecture(self):
        with self.assertRaises(ContractError):
            validate_target({"schema_version": 1, "target_id": "x"})
        record = {"schema_version": 1, "target_id": "x", "architecture": "910C", "framework": "sglang", "model_id": "m"}
        with self.assertRaises(ContractError):
            validate_target(record)

    def test_versioned_run_decision_and_knowledge_records_require_identity(self):
        valid = {
            "run": {"schema_version": 1, "run_id": "r", "target_id": "t", "candidate_id": "c", "status": "done", "evidence_dir": "e/r"},
            "decision": {"schema_version": 1, "decision_id": "d", "run_ids": ["r"], "verdict": "rejected", "reason": "fixture"},
            "knowledge": {"schema_version": 1, "knowledge_id": "k", "status": "unverified", "claim": "h", "applicability": {}, "evidence_refs": ["e/r"]},
        }
        for kind, record in valid.items():
            with self.subTest(kind=kind):
                self.assertIs(validate_record(record, kind), record)
                with self.assertRaises(ContractError):
                    validate_record({key: value for key, value in record.items() if key != "schema_version"}, kind)

    def test_candidate_path_allowlist_and_protected_path(self):
        candidate = {"schema_version": 1, "candidate_id": "c", "hypothesis": "h", "expected_metrics": ["tpot"],
                     "validation_plan": "p", "files": ["src/engine/kernel.cc"]}
        self.assertEqual(validate_candidate(candidate, ["src/engine/"]), candidate)
        for path in ("../../secret", "experiments/ascend910b/benchmark.py", "other/file.cc"):
            with self.subTest(path=path), self.assertRaises(ContractError):
                validate_candidate({**candidate, "files": [path]}, ["src/engine/"])

    def test_protected_asset_digest_detects_candidate_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "acceptance.json"
            path.write_text("baseline", encoding="utf-8")
            before = protected_asset_hashes(["acceptance.json"], temp)
            validate_protected_hashes(before, dict(before))
            path.write_text("changed", encoding="utf-8")
            with self.assertRaises(ContractError):
                validate_protected_hashes(before, protected_asset_hashes(["acceptance.json"], temp))

    def test_benchmark_normalizer_preserves_metrics_and_rejects_missing(self):
        summary = {"attempted": 3, "valid": 2, "failed": 1, "wall_s": 5, "output_tokens_s": 4,
                   "passed": False, "metrics": {name: dict.fromkeys(("mean", "p50", "p95", "p99"), 1)
                                                 for name in ("ttft_s", "tpot_ms", "e2e_s")}}
        normalized = normalize_benchmark(summary, "sglang", "eager")
        self.assertEqual(normalized["output_tokens_s"], summary["output_tokens_s"])
        self.assertEqual(normalized["metrics"], summary["metrics"])
        with self.assertRaises(ContractError):
            normalize_benchmark({**summary, "metrics": {}}, "sglang", "eager")

    def test_evidence_redacts_secrets_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle = EvidenceBundle(temp, "task", "run-1")
            path = bundle.write_json("run.json", {"api_token": "secret", "log": "Bearer abc.def"})
            saved = json.loads(path.read_text())
            self.assertEqual(saved["api_token"], "[REDACTED]")
            self.assertIn("Bearer [REDACTED]", saved["log"])
            with self.assertRaises(FileExistsError):
                bundle.write_json("run.json", {})

    def test_dry_run_never_executes_and_rejects_unknown_command(self):
        root = Path(__file__).resolve().parents[3]
        plan = DryRunRunner(root).plan("benchmark", ["--requests", "2"])
        self.assertFalse(plan["executed"])
        self.assertFalse(plan["remote_access"])
        with self.assertRaises(ValueError):
            DryRunRunner(root).plan("ssh", ["arbitrary"])

    def test_device_protection_stops_without_retry_semantics(self):
        self.assertTrue(check_device("OK", 70, EXPECTED_CPUS).allowed)
        self.assertFalse(check_device("Alarm", 70, EXPECTED_CPUS).allowed)
        self.assertFalse(check_device("OK", 100, EXPECTED_CPUS).allowed)
        self.assertFalse(check_device("OK", 70, set(range(32))).allowed)

    def test_fingerprint_drift_and_service_mode_are_rejected(self):
        expected = dict(FROZEN_RUNTIME)
        validate_fingerprint(expected, dict(expected))
        for key in expected:
            missing = {k: v for k, v in expected.items() if k != key}
            drift = "sha256:" + "0" * 64 if key in ("image_digest", "source_revision") else "drift"
            with self.subTest(key=key, case="drift"), self.assertRaises(ValueError):
                validate_fingerprint(expected, {**expected, key: drift})
            with self.subTest(key=key, case="missing on both sides"), self.assertRaises(ValueError):
                validate_fingerprint(missing, missing)
        unavailable = {**expected, "firmware": "NA"}
        with self.assertRaises(ValueError):
            validate_fingerprint(unavailable, unavailable)
        identity = {key: "same" for key in ("framework", "mode", "model_id", "target_id", "contract_digest")}
        with self.assertRaises(ValueError):
            require_service_identity(identity, {**identity, "framework": "vllm-ascend"})

    def test_diagnostic_findings_cite_evidence_and_list_gaps(self):
        result = diagnose({"host_wait_fraction": 0.2}, "profile/run-1.json")
        self.assertEqual(result["findings"][0]["evidence_refs"], ["profile/run-1.json"])
        self.assertIn("cube_utilization", result["missing_observations"])

    def test_provider_status_distinguishes_unavailable_and_fixture(self):
        self.assertEqual(UnconfiguredCANNBot().probe("910B4").state, "unavailable")
        provider = FixtureProvider({"hypothesis": "fixture"})
        self.assertEqual(provider.probe("910C").state, "unsupported-architecture")
        self.assertEqual(provider.probe("910B4").state, "supported")

    def test_build_and_correctness_gates(self):
        self.assertFalse(build_gate(1, None)["passed"])
        self.assertFalse(build_gate(0, "sha256:abc")["passed"])
        self.assertTrue(build_gate(0, "sha256:" + "a" * 64)["passed"])
        self.assertFalse(correctness_gate({"token": 10}, {"token": 12}, {"token": 0})["passed"])

    def test_iteration_persists_and_enforces_budget(self):
        state = IterationState("i1", budget_runs=1)
        for status in ("preflighted", "baseline-ready", "profiled", "diagnosed", "candidate-ready", "build-passed", "correctness-passed", "measuring"):
            state.transition(status)
        state.consume_run()
        with self.assertRaises(RuntimeError):
            state.consume_run()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state.json"
            state.save(path)
            self.assertEqual(IterationState.load(path), state)

    def test_latency_only_screen_cannot_promote_and_rejects_regression(self):
        baseline = {"primary": [100, 101, 99], "secondary": [50, 51, 50]}
        candidate = {"primary": [90, 91, 89], "secondary": [49, 49, 50]}
        result = adjudicate_paired(baseline, candidate, "primary", 0.05, 0.02, 0.1)
        self.assertEqual(result["verdict"], "screen-only")
        self.assertEqual(result["promotion"], "none")
        regressed = {"primary": [80, 80, 81], "secondary": [60, 61, 60]}
        self.assertEqual(adjudicate_paired(baseline, regressed, "primary", 0.05, 0.02, 0.1)["verdict"], "rejected")

    def test_local_end_to_end_dry_run_is_resumable_and_deterministic(self):
        target = validate_target({"schema_version": 1, "target_id": "fixture-910b4", "architecture": "910B4",
                                  "framework": "sglang", "model_id": "fixture-model"})
        summary = {"attempted": 3, "valid": 3, "failed": 0, "wall_s": 10, "output_tokens_s": 300,
                   "passed": True, "metrics": {name: {"mean": value, "p50": value, "p95": value, "p99": value}
                                                for name, value in (("ttft_s", 0.2), ("tpot_ms", 8), ("e2e_s", 1.5))}}
        baseline = normalize_benchmark(summary, target["framework"], "eager")
        diagnostic = diagnose({"host_wait_fraction": 0.2}, "baseline/profile.json")
        provider = FixtureProvider({"hypothesis": "reduce host wait", "expected_metrics": ["tpot_ms"],
                                    "validation_plan": "frozen correctness then paired benchmark"})
        self.assertEqual(provider.probe(target["architecture"]).state, "supported")
        proposal = {"schema_version": 1, "candidate_id": "fixture-candidate", **provider.propose({"context_digest": "ctx"}),
                    "files": ["src/engine/dispatch.cc"]}
        validate_candidate(proposal, ["src/engine/"])
        with self.assertRaises(ContractError):
            validate_candidate({**proposal, "files": ["experiments/ascend910b/benchmark.py"]}, ["src/engine/"])
        self.assertTrue(build_gate(0, "sha256:" + "a" * 64)["passed"])
        self.assertTrue(correctness_gate({"token_ids": 1}, {"token_ids": 1}, {"token_ids": 0})["passed"])
        state = IterationState("fixture-iteration", budget_runs=6)
        for status in ("preflighted", "baseline-ready", "profiled", "diagnosed", "candidate-ready", "build-passed", "correctness-passed", "measuring"):
            state.transition(status)
        baseline_runs = {"primary": [100, 101, 99], "secondary": [50, 51, 50]}
        candidate_runs = {"primary": [90, 91, 89], "secondary": [49, 49, 50]}
        verdict = adjudicate_paired(baseline_runs, candidate_runs, "primary", 0.05, 0.02, 0.1)
        state.transition("device-run-complete")
        state.transition("adjudicated")
        state.transition("rejected", "no independent confirmation")
        with tempfile.TemporaryDirectory() as temp:
            bundle = EvidenceBundle(temp, "fixture-task", state.iteration_id)
            bundle.write_json("baseline.json", baseline)
            bundle.write_json("diagnostic.json", diagnostic)
            bundle.write_json("candidate.json", proposal)
            bundle.write_json("decision.json", verdict)
            state_path = Path(temp) / "state.json"
            state.save(state_path)
            resumed = IterationState.load(state_path)
            restored = adjudicate_paired(baseline_runs, candidate_runs, "primary", 0.05, 0.02, 0.1)
        self.assertEqual(resumed, state)
        self.assertEqual(restored, verdict)
        self.assertEqual(restored["promotion"], "none")

    def test_device_lease_is_exclusive_and_released_by_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "device.lock"
            first = DeviceLease(path, "run-a")
            first.acquire()
            with self.assertRaises(LeaseBusy):
                DeviceLease(path, "run-b").acquire()
            first.release()
            with DeviceLease(path, "run-b") as second:
                self.assertTrue(second.acquired)
            self.assertFalse(path.exists())

    def test_knowledge_context_filters_stack_and_keeps_evidence_states_separate(self):
        target = {key: value for key, value in zip(("architecture", "framework", "mode", "model_id", "stack_digest"),
                                                    ("910B4", "sglang", "eager", "m", "stack-a"))}
        def record(state, suffix, stack="stack-a"):
            return {"schema_version": 1, "knowledge_id": suffix, "status": state, "claim": suffix,
                    "applicability": {**target, "stack_digest": stack}, "evidence_refs": ["run/" + suffix]}
        context = agent_context([record("verified", "v"), record("disproven", "d"),
                                 record("unverified", "u"), record("verified", "other", "stack-b")], target)
        self.assertEqual([item["knowledge_id"] for item in context["verified"]], ["v"])
        self.assertEqual([item["knowledge_id"] for item in context["disproven"]], ["d"])
        self.assertEqual([item["knowledge_id"] for item in context["unverified"]], ["u"])

    def test_service_adapters_keep_framework_identity_distinct(self):
        summary = {"attempted": 1, "valid": 1, "failed": 0, "wall_s": 1, "output_tokens_s": 8,
                   "passed": True, "metrics": {name: dict.fromkeys(("mean", "p50", "p95", "p99"), 1)
                                                for name in ("ttft_s", "tpot_ms", "e2e_s")}}
        self.assertEqual(normalize_sglang(summary, "eager")["framework"], "sglang")
        self.assertEqual(normalize_vllm_ascend(summary, "eager")["framework"], "vllm-ascend")


if __name__ == "__main__":
    unittest.main()
