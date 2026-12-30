import json
from pathlib import Path
import tempfile
import unittest

from rsi.contracts import ContractError
from rsi.diagnostics import diagnose
from rsi.profiling import profile_phase


# Synthetic phase counters, not silicon measurements.
DECODE = {"graph_fallback_count": 1, "host_wait_fraction": .15, "metadata_transfer_bytes": 2048,
          "moe_route_imbalance": 1.5, "cube_utilization": .42, "kv_bandwidth_utilization": .39,
          "pipeline_idle_fraction": .2, "memory_pressure_bytes": 4096}


class DiagnosticTests(unittest.TestCase):
    def test_existing_cann_capture_is_phase_linked(self):
        root = (Path(__file__).resolve().parents[1] / "hybrid/w8-55217/evidence/v2-dec11-qualification"
                / "profile-wave-mapped-eager.H5xWoo")
        for phase, copies, waits in (("prefill", 43347, 43197), ("decode", 16, 8)):
            result = profile_phase(root / "phase-profile.json", root / "exported-trace-0.json.gz", phase)
            self.assertEqual(result["run_id"], root.name)
            self.assertEqual(result["observations"]["acl_memcpy_count"], copies)
            self.assertEqual(result["observations"]["host_wait_count"], waits)
            self.assertIn(f"#/summary/{phase}", result["counter_refs"]["host_wait_fraction"])
            self.assertIn("metadata_transfer_bytes", result["diagnosis"]["missing_observations"])
            self.assertNotIn("graph_fallback_count", result["observations"])
        self.assertAlmostEqual(result["observations"]["host_wait_fraction"], .11125 / 986.2555)

    def test_runtime_counters_require_exact_trace_phase_and_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile, trace, extra = root / "summary.json", root / "trace_view.json", root / "runtime.json"
            trace.write_text("[]")
            profile.write_text(json.dumps(dict(trace_files=[trace.name], cpu_stage_tags={}, csv_headers_rows={},
                observed_memcpy_gmm_kernel_tags={}, cpu_stage_tags_by_phase={"strata::decode": {
                    "strata::graph_replay": {"calls": 9}, "strata::metadata_transfer": {"calls": 2}}})))
            base = profile_phase(profile, trace, "decode")
            counters = dict(run_id=root.name, phase="decode", trace_sha=base["trace_sha"],
                            counters=dict(graph_fallback_count=1, metadata_transfer_bytes=128, acl_count=10))
            extra.write_text(json.dumps(counters))
            result = profile_phase(profile, trace, "decode", runtime=extra)
            self.assertEqual(result["observations"]["graph_replay_count"], 9)
            self.assertEqual(result["observations"]["metadata_transfer_count"], 2)
            self.assertEqual(result["diagnosis"]["findings"][0]["evidence_refs"][0], result["timeline"])
            for bad in (dict(run_id="different"), dict(phase="prefill"), dict(trace_sha="wrong"),
                        dict(counters={"graph_replay_count": 19})):
                extra.write_text(json.dumps({**counters, **bad}))
                with self.assertRaises(ContractError):
                    profile_phase(profile, trace, "decode", runtime=extra)

    def test_trace_mapping_and_order(self):
        refs = {key: f"run-1/trace_view.json#traceEvents/{i}" for i, key in enumerate(DECODE)}
        args = dict(run_id="run-1", phase="decode", counter_refs=refs)
        result = diagnose(DECODE, "run-1/profile.json", **args)
        self.assertEqual(result, diagnose(dict(reversed(list(DECODE.items()))), "run-1/profile.json", **args))
        self.assertEqual(result["next_action"], "validate-hypotheses")
        rows = result["findings"]
        self.assertEqual({row["topic"] for row in rows}, {"graph-fallback", "host-npu-sync", "metadata-transfer",
                         "moe-routing", "gemm-utilization", "attention-kv", "mte-vector-cube", "memory-pressure"})
        self.assertEqual(rows[0]["topic"], "host-npu-sync")
        for item in rows:
            self.assertEqual(item["evidence_refs"][1], refs[item["counter"]])
            self.assertEqual(item["phase"], "decode")
            self.assertIn(item["counter"], item["hypothesis"])
            self.assertEqual(item["value"], DECODE[item["counter"]])

    def test_missing_or_invalid_counters_are_not_bottlenecks(self):
        invalid = dict(host_wait_fraction=float("nan"), cube_utilization=1.1, memory_pressure_bytes=-1,
                       graph_fallback_count=True)
        result = diagnose(invalid, "profile.json")
        self.assertEqual(result["findings"], [])
        self.assertEqual(set(result["invalid_observations"]), set(invalid))
        self.assertIn("metadata_transfer_bytes", result["missing_observations"])
        self.assertEqual(result["next_action"], "collect-observations")
        self.assertEqual(diagnose(DECODE, "profile.json")["next_action"], "collect-observations")
        with self.assertRaises(ContractError):
            diagnose(DECODE, "")
