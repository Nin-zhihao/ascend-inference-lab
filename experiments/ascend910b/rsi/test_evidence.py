import tempfile
import unittest

from rsi.contracts import ContractError
from rsi.evidence import EvidenceBundle


class ArchiveTests(unittest.TestCase):
    def test_reopen_linked_outcomes_and_detect_drift(self):
        with tempfile.TemporaryDirectory() as root:
            for status in ("baseline", "candidate", "rejected", "stopped"):
                bundle = EvidenceBundle(root, "task", status)
                bundle.write_json("raw/result.json", dict(status=status, token_ids=[1, 2], output_tokens_s=3.5))
                ref = None if status == "baseline" else "baseline"
                bundle.seal(target_id="910b4", candidate_id="base" if not ref else "c1", status=status,
                            reason="guard" if status == "stopped" else "fixture", baseline_run_id=ref)
                with self.assertRaises(FileExistsError):
                    bundle.write_json("extra.json", {})
                restored = EvidenceBundle(root, "task", status).restore()
                self.assertEqual(restored["index"]["baseline_run_id"], ref)
                self.assertEqual(restored["index"]["status"], status)
                self.assertEqual(restored["artifacts"]["raw/result.json"],
                                 dict(status=status, token_ids=[1, 2], output_tokens_s=3.5))
            other = EvidenceBundle(root, "task", "other")
            other.write_json("raw.json", {})
            with self.assertRaises(ContractError):
                other.seal(target_id="other", candidate_id="c2", status="candidate", reason="test",
                           baseline_run_id="baseline")
            baseline = EvidenceBundle(root, "task", "baseline")
            (baseline.path / "raw/result.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "digest mismatch"):
                EvidenceBundle(root, "task", "rejected").restore()

    def test_credentials_and_path_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            for task, run in (("task", ".."), ("task", ""), ("..", "a"), ("task", "a/b")):
                with self.assertRaises(ContractError):
                    EvidenceBundle(root, task, run)
            bundle = EvidenceBundle(root, "task", "run")
            for name in ("../leak.json", "a/../b.json", "a\\b.json", "C:/a.json", "index.json"):
                with self.assertRaises(ContractError):
                    bundle.write_json(name, {})
            raw = dict(env={"unrelated": "SENSITIVE"}, config=[dict(api_key="SENSITIVE", ssh_config="SENSITIVE")],
                       args=["--password", "SENSITIVE", "--api-key=SENSITIVE", "--output-tokens", "4"],
                       log="Bearer SENSITIVE password=SENSITIVE", url="https://a:SENSITIVE@example.org",
                       token_ids="SENSITIVE", output_token_count=4)
            data = bundle.write_json("raw.json", raw).read_text(encoding="utf-8")
            self.assertNotIn("SENSITIVE", data)
            self.assertIn('"output_token_count": 4', data)
