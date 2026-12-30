"""Exercise the worker, evidence and dispatch loop without Docker or NPU access."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from rsi import worker_remote as worker
from rsi.runner import AllowlistRunner, run_queue


class ProtectionTests(unittest.TestCase):
    def test_smoke_runbook_without_device(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "inputs.json"
            inputs.write_text("[[1, 2, 3]]")

            def docker(argv, **kwargs):
                if "{{.State.Running}}" in argv:
                    return "true"
                if "{{.State.Status}}" in argv:
                    return "exited"
                return ""

            with (patch.object(worker, "ROOT", root), patch.object(worker, "INPUT", str(inputs)),
                  patch.object(worker, "run", side_effect=docker), patch("builtins.print"),
                  patch.object(worker, "runtime_fingerprint", return_value=worker.FROZEN_RUNTIME),
                  patch.object(worker, "inspect_preflight", return_value={"model_realpath": "/fixture"}),
                  patch.object(worker, "sample_guard", return_value=dict(health="OK", temperature_c=50)),
                  patch.object(worker, "request_health", return_value=200),
                  patch.object(worker, "request_json", return_value={"output_ids": [4, 5, 6, 7]}) as generate):
                self.assertEqual(worker.run_smoke(), 0)
                generate.assert_called_once()
            directory, = root.glob("run-*")
            result = json.loads((directory / "result.json").read_bytes())
            self.assertEqual(result["status"], "smoke_passed")
            self.assertEqual(result["retries"], 0)
            self.assertFalse(result["performance_claim"] or result["human_recovery_required"])
            self.assertFalse((root / "device-0.lease").exists())
            self.assertEqual(json.loads((directory / "container.json").read_bytes())["state"], "exited")

    def test_stop_cancels_queue_and_holds_lease(self):
        cases = [("Alarm", 45, worker.EXPECTED_CPUS, "NA", "health"),
                 ("OK", 100, worker.EXPECTED_CPUS, "NA", "temperature"),
                 ("OK", 46, frozenset(range(32)), "NA", "affinity"),
                 ("OK", 46, worker.EXPECTED_CPUS, "80E20207", "device error")]
        for health, temp, cpus, code, cause in cases:
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                project = Path(__file__).resolve().parents[3]
                queue = [AllowlistRunner(project, root, "smoke", []) for _ in range(2)]
                stops = []

                def fake_command(argv, **kwargs):
                    if "health" in argv:
                        return f"Health Status : {health}\nError Code : {code}"
                    if "temp" in argv:
                        return f"Temperature (C) : {temp}"
                    if "{{.State.Running}}" in argv:
                        return "true"
                    if "{{.HostConfig.CpusetCpus}}" in argv:
                        return worker.CPUSET
                    if "top" in argv:
                        return "PID COMMAND\n100 python\n101 python"
                    if "stop" in argv:
                        stops.append(argv[-1])
                    if "{{.State.Status}}" in argv:
                        return "exited"
                    return ""

                def dispatch(argv, **kwargs):
                    return subprocess.CompletedProcess(argv, worker.run_smoke())

                with (patch.object(worker, "ROOT", root), patch.object(worker, "run", fake_command),
                      patch.object(worker, "inspect_preflight", return_value={"model_realpath": "/fixture"}),
                      patch.object(worker, "runtime_fingerprint", return_value=worker.FROZEN_RUNTIME),
                      patch.object(worker, "request_health", return_value=200),
                      patch.object(worker, "request_json") as request,
                      patch.object(worker.os, "sched_getaffinity", create=True,
                                   side_effect=lambda pid: cpus if pid == 101 else worker.EXPECTED_CPUS),
                      patch("rsi.runner.subprocess.run", side_effect=dispatch) as execute, patch("builtins.print")):
                    result = run_queue(queue)
                    self.assertEqual((result["status"], result["cancelled"], result["retries"]), ("stopped", 1, 0))
                    execute.assert_called_once()
                    request.assert_not_called()
                    with self.assertRaises(FileExistsError):
                        worker.run_smoke()
                lease = json.loads((root / "device-0.lease").read_bytes())
                directory = root / lease["run_id"]
                saved = json.loads((directory / "result.json").read_bytes())
                self.assertEqual(saved["status"], "stopped")
                self.assertTrue(saved["human_recovery_required"])
                self.assertIn(cause, saved["stop_reason"])
                self.assertEqual(stops, [saved["container"]])
                self.assertEqual(json.loads((directory / "fingerprint.json").read_bytes()), worker.FROZEN_RUNTIME)
                self.assertIn("--cpuset-cpus", json.loads((directory / "launch.json").read_bytes()))

    def test_worker_affinity_and_unreadable_device_stop(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(worker.os, "sched_getaffinity", create=True,
                                                                  return_value=set(range(32))):
            with patch.object(worker, "npu_sample", return_value=("OK", 42, "fixture")):
                with self.assertRaisesRegex(worker.StopRun, "affinity"):
                    worker.sample_guard("fixture", Path(folder))
            with patch.object(worker, "npu_sample", side_effect=OSError("device unavailable")):
                with self.assertRaises(OSError):
                    worker.sample_guard("fixture", Path(folder))
