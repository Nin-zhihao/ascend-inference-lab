import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi.runner import AllowlistRunner, DryRunRunner

ROOT = Path(__file__).resolve().parents[3]


class RunnerTests(unittest.TestCase):
    def test_invalid_arguments_never_execute(self):
        with patch("rsi.runner.subprocess.run") as run:
            for name, args in (("ssh", ["host"]), ("smoke", ["--probe-only"]),
                               ("benchmark", ["--requests", "1;id"]),
                               ("benchmark", ["--url", "http://example.org"]),
                               ("benchmark", ["--requests", "1", "--requests", "2"]),
                               ("audit", ["run", "--inputs", "../secret.json"]),
                               ("profile-summary", ["/etc", "test.json"]),
                               ("profile-summary", ["C:\\Users", "test.json"]),
                               ("profile-summary", ["a/../private", "test.json"])):
                with self.subTest(command=name, args=args), self.assertRaises(ValueError):
                    DryRunRunner(ROOT).plan(name, args)
            self.assertFalse(DryRunRunner(ROOT).plan("smoke")["executed"])
            run.assert_not_called()

    def test_fixed_smoke_no_credentials_or_retry(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"SSH_AUTH_SOCK": "private"}), \
                patch("rsi.runner.subprocess.run") as run:
            run.return_value.returncode = 1
            run.return_value.stderr = b"private"
            runner = AllowlistRunner(ROOT, Path(folder), "smoke", [])
            with self.assertRaises(ValueError):
                runner.execute("smoke", ["--password", "private"])
            result = runner.execute("smoke", [])
            self.assertNotIn("private", json.dumps(result))
            self.assertNotIn("SSH_AUTH_SOCK", run.call_args.kwargs["env"])
            self.assertFalse(run.call_args.kwargs["shell"])
            self.assertEqual(run.call_args.args[0][:3], ["taskset", "-c", "0-7,12-31"])
            self.assertEqual(result["status"], "stopped")
            with self.assertRaises(ValueError):
                runner.execute("smoke", [])
            run.assert_called_once()

    def test_real_profile_summary_in_private_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "trace").mkdir()
            (root / "trace/trace_view.json").write_text("[]", encoding="utf-8")
            args = ["trace", "profile.json"]
            runner = AllowlistRunner(ROOT, root, "profile-summary", args)
            with self.assertRaises(ValueError):
                runner.execute("profile-summary", ["trace", "other.json"])
            result = runner.execute("profile-summary", args)
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(json.loads((root / "profile.json").read_bytes())["trace_files"], ["trace_view.json"])
