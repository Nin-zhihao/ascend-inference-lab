import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from rsi import services, worker_remote as worker
from rsi.contracts import ContractError
from rsi.evidence import EvidenceBundle
from rsi.guards import require_service_identity
from rsi.runner import AllowlistRunner
from rsi.services import W8_CLIENT_SHA, load_sglang_cell
from rsi.smoke import check_samples, replay_smoke

W8 = Path(__file__).resolve().parents[1] / "hybrid/w8-55217"
PAIR = W8 / "evidence/v2-dec11-qualification/graph-primary-pair.tESz0V"


class ServiceTests(unittest.TestCase):
    def test_real_smoke_replays_without_promotion_or_baseline_replacement(self):
        job = EvidenceBundle(Path(__file__).parent / "evidence", "sglang-graph-c8", "smoke-6.3-20261228T012746Z")
        decision = replay_smoke(job)
        self.assertEqual(decision["correctness"]["matched_sequences"], 40)
        self.assertEqual(decision["promotion"], "none")
        self.assertFalse(decision["performance_claim"])
        with self.assertRaises(ContractError):
            job.restore(require_baseline=True)
        artifacts = job.restore()["artifacts"]
        run = decision["run_ids"][1]
        device, service = artifacts[f"{run}/npu.json"], artifacts[f"{run}/monitor.json"]
        with self.assertRaises(ContractError):
            check_samples(device, service[:-1])
        device[0]["temperature_c"] = 100
        with self.assertRaises(worker.StopRun):
            check_samples(device, service)

    def test_missing_and_unsupported_metrics_are_not_zero(self):
        graph = load_sglang_cell(PAIR / "8192-1024-c8", "graph")
        self.assertEqual(services.service_metric(graph, "failed"), 0)
        for name in ("ttft_s", "tpot_ms", "e2e_s"):
            for stat in ("mean", "p50", "p99", "p999"):
                with self.assertRaises(ContractError):
                    services.service_metric(graph, name, stat)
            for bad in (None, False, -1, float("nan")):
                with self.assertRaises(ContractError):
                    services.service_metric({"metrics": {name: {"p95": bad}}}, name, "p95")
        for name in ("valid", "failed", "attempted", "wall_s", "output_tokens_s", "speedup"):
            with self.assertRaises(ContractError):
                services.service_metric({}, name)

    def test_vllm_ascend_probes_are_not_interchangeable(self):
        root = W8.parents[1] / "evidence"
        ref = "2e36c18129e7fcf30936d23d9c0f8b465ba430d9a5571af7c95869dfe35bb48c"
        graph = services.load_vllm_probe(root / "e1-formal-graph-probe", reference_sha=ref, health_http=200)
        eager = services.load_vllm_probe(root / "e1-formal-eager-probe", reference_sha=ref, health_http=503)
        self.assertTrue(graph["text_correct"] and graph["health_ok"])
        self.assertFalse(eager["text_correct"] or eager["health_ok"])
        self.assertEqual(graph["mode"], "graph")
        self.assertEqual(eager["mode"], "eager")
        self.assertEqual(graph["output_tokens_s"], 160.8254488276606)
        self.assertEqual(eager["metrics"]["tpot_ms"]["p95"], 180.45857322595697)
        identity = dict(graph, target_id="probe")
        require_service_identity(identity, identity)
        for other in (dict(eager, target_id="probe"), dict(identity, framework="sglang"), graph):
            with self.assertRaises(ValueError):
                require_service_identity(identity, other)
        raw = services.load_vllm_probe(root / "e1-formal-graph-probe")
        self.assertIsNone(raw["health_ok"])
        self.assertIsNone(raw["text_correct"])

    def test_real_graph_bundle_reconciles_and_rejects_drift(self):
        bundle = EvidenceBundle(Path(__file__).parent / "evidence", "sglang-graph-c8",
                                "run-20261226T082616Z-f8602fd4")
        records = bundle.restore(require_baseline=True)["artifacts"]
        measured = services.load_graph_baseline(bundle.path)
        self.assertEqual(measured, records["normalized.json"])
        self.assertEqual((measured["valid"], measured["failed"], measured["performance_claim"]), (40, 0, False))
        for name, change in (("audit.json", {"p95": {}}), ("result.json", {"human_recovery_required": True}),
                             ("preflight.json", {"checkpoint_sha": "other"}), ("container.json", {"state": "running"})):
            def altered(path):
                key = path.relative_to(bundle.path).as_posix()
                return {**records[key], **change} if key == name else records[key]

            with self.subTest(name=name), patch.object(services, "read_json", altered), self.assertRaises(ContractError):
                services.load_graph_baseline(bundle.path)

    def test_graph_correctness_rejects_drift_even_with_unchanged_summary(self):
        baseline = EvidenceBundle(Path(__file__).parent / "evidence", "sglang-graph-c8",
                                  "run-20261226T082616Z-f8602fd4").restore(require_baseline=True)
        audit = baseline["artifacts"]["audit.json"]
        worker.verify_graph_outputs(audit)
        audit["outputs"][0] = "0" * 64
        with self.assertRaisesRegex(worker.StopRun, "correctness"):
            worker.verify_graph_outputs(audit)

    def test_graph_profile_is_pinned_to_frozen_cell(self):
        manifest = json.loads((PAIR / "8192-1024-c8/manifest.json").read_bytes())
        worker.verify_graph_manifest(manifest)
        self.assertEqual(worker.server_command(True), manifest["cmd"][1].strip())
        self.assertIn("--disable-cuda-graph ", worker.server_command(False))
        self.assertNotEqual(worker.GRAPH_RUNTIME["image_digest"], worker.FROZEN_RUNTIME["image_digest"])
        for key in ("population_sha", "client_sha", "image", "cell", "input_sha", "scope"):
            with self.subTest(key=key), self.assertRaisesRegex(worker.StopRun, key):
                worker.verify_graph_manifest({**manifest, key: None})

    def test_graph_runner_disallows_overrides_and_repeats(self):
        project = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as folder, patch("rsi.runner.subprocess.run") as execute:
            with self.assertRaises(ValueError):
                AllowlistRunner(project, Path(folder), "graph-c8", ["--requests", "80"])
            runner = AllowlistRunner(project, Path(folder), "graph-c8", [])
            runner.execute("graph-c8", [])
            self.assertEqual(execute.call_args.args[0][-1], "--graph-c8")
            with self.assertRaises(ValueError):
                runner.execute("graph-c8", [])
            execute.assert_called_once()

    def test_graph_client_stops_on_guard_signal(self):
        stop = threading.Event()
        with (tempfile.TemporaryDirectory() as folder, patch.object(worker, "sha256", return_value=W8_CLIENT_SHA),
              patch.object(worker.subprocess, "Popen") as launch,
              patch.object(worker.os, "sched_getaffinity", create=True, side_effect=lambda pid: stop.set() or worker.EXPECTED_CPUS)):
            launch.return_value.poll.return_value = None
            with self.assertRaisesRegex(worker.StopRun, "interrupted"):
                worker.run_graph_cell("fixture", Path(folder), stop)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0][-6:], ["8192", "8", "--domain", "mixed-domain", "--quick-output", "1024"])
            launch.return_value.kill.assert_called_once()
            launch.return_value.wait.assert_called_once()

    def test_frozen_w8_quick_cell_preserves_id_based_metrics(self):
        directory = PAIR / "8192-1024-c8"
        self.assertEqual(hashlib.sha256((W8 / "w8_service_cell.py").read_bytes()).hexdigest(), W8_CLIENT_SHA)
        for name, digest in (("manifest.json", "9b04f2e0d3d7927c9317110f5fd61c5de8026266416adaa36f3f8d2e8f8b4bf7"),
                             ("summary.json", "744b869f537057d4cc61043d51a49106c434e84b73447a75d963d9a3dd668a3d")):
            self.assertEqual(hashlib.sha256((directory / name).read_bytes()).hexdigest(), digest)
        raw = json.loads((directory / "summary.json").read_bytes())
        result = load_sglang_cell(directory, "graph")
        self.assertEqual(result["scope"], "quick")
        self.assertEqual(result["failed"], raw["attempted"] - raw["ok"])
        self.assertEqual(result["output_tokens_s"], raw["committed_tok_s"])
        self.assertAlmostEqual(result["output_tokens_s"], 40960 / raw["wall_s"])
        self.assertNotEqual(result["output_tokens_s"], raw["steady_decode"]["tok_s"])
        for key, source in (("ttft_s", "ttft"), ("tpot_ms", "tpot_ms"), ("e2e_s", "e2e")):
            self.assertEqual(result["metrics"][key], {"p95": raw["p95"][source]})

    def test_incomplete_concurrency_or_wrong_mode_is_not_comparable(self):
        for concurrency, mode in ((16, "graph"), (8, "eager")):
            with self.subTest(concurrency=concurrency, mode=mode), self.assertRaisesRegex(ContractError, "concurrency"):
                load_sglang_cell(PAIR / f"8192-1024-c{concurrency}", mode)
