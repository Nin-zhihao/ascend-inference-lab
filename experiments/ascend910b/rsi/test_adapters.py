"""Check the adapters against the original scripts, without contacting a service."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from benchmark import summarize
from rsi.adapters import (load_audit_report, load_benchmark_summary, load_freeze_manifest,
                          load_profile_summary, normalize_audit, normalize_benchmark,
                          normalize_freeze_manifest, profile_reference)
from rsi.contracts import ContractError


class AdapterTests(unittest.TestCase):
    def test_original_scripts_round_trip(self):
        scripts = Path(__file__).resolve().parents[1]
        rows = [dict(sequence=i, started=i, ended=i + 1, first_content=i + delay,
                     last_content=i + .9, http_status=200, sse_done=True, error=None,
                     usage=dict(prompt_tokens=2, completion_tokens=3))
                for i, delay in enumerate((.2, .4))]
        rows.append(dict(sequence=2, started=2, ended=4, http_status=500))
        summary = summarize(rows, 2, 3)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def save(name, data):
                path = root / name
                path.write_text(json.dumps(data), encoding="utf-8")
                return path

            inputs = save("inputs.json", [[1, 2], [3, 4], [5, 6]])
            digest = hashlib.sha256(inputs.read_bytes()).hexdigest()
            freeze = dict(input_tokens=2, input_sha256=digest, engine_launch={"mode": "eager"})
            save("freeze.json", freeze)
            save("manifest.json", dict(input_sha256=digest, frozen=freeze,
                                       arguments=dict(requests=3, output_tokens=3)))
            save("summary.json", summary)
            (root / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            save("trace_view.json", [dict(ph="X", name="strata::decode", ts=0, dur=10, pid=1, tid=2),
                                     dict(ph="X", name="Memcpy", dur=4)])
            subprocess.run([sys.executable, scripts / "audit_run.py", root, "--inputs", inputs],
                           check=True, capture_output=True)
            subprocess.run([sys.executable, scripts / "profile_summarize.py", root, root / "profile.json"],
                           check=True, capture_output=True)

            def snapshot():
                return {p.name: p.read_bytes() for p in root.iterdir()}

            before = snapshot()
            result = load_benchmark_summary(root / "summary.json", "sglang", "eager")
            self.assertEqual({key: result[key] for key in summary}, summary)
            self.assertFalse(result["passed"])
            audit = load_audit_report(root / "audit.json", "sglang", "eager")
            for key, value in json.loads(before["audit.json"]).items():
                if key != "source":
                    self.assertEqual(audit[key], value)
            self.assertEqual(audit["output_tokens_s"], result["output_tokens_s"])
            identity = load_freeze_manifest(root / "freeze.json")
            self.assertEqual({key: identity[key] for key in freeze}, freeze)
            profile = load_profile_summary(root / "profile.json")
            self.assertEqual(profile["profile"], json.loads(before["profile.json"]))
            self.assertEqual(profile["source_path"], str(root / "profile.json"))
            self.assertEqual(snapshot(), before)

    def test_no_samples_and_invalid_records(self):
        failed = summarize([dict(started=0, ended=1, http_status=500)], 2, 3)
        result = normalize_benchmark(failed, "sglang", "eager")
        self.assertIsNone(result["metrics"]["tpot_ms"]["p99"])
        for change in (dict(passed="false"), dict(metrics=None), dict(output_tokens_s=float("nan")),
                       dict(valid=True), dict(metrics={**failed["metrics"], "ttft_s": {"mean": 1}})):
            with self.subTest(change=change), self.assertRaises(ContractError):
                normalize_benchmark({**failed, **change}, "sglang", "eager")
        with self.assertRaises(ContractError):
            normalize_freeze_manifest(dict(input_tokens=1, input_sha256="x" * 64, engine_launch={}))
        for passed in (True, False):
            with self.assertRaises(ContractError):
                normalize_audit(dict(passed=passed), "sglang", "eager")
        with self.assertRaises(ContractError):
            profile_reference({}, "profile.json")
