from pathlib import Path
import tempfile
import unittest

from rsi.contracts import ContractError
from rsi.workspace import snapshot, stage_candidate


def fixture(root):
    baseline = root / "baseline"
    (baseline / "engine").mkdir(parents=True)
    (baseline / "engine/run.cc").write_bytes(b"old\r\nlast")
    (baseline / "threshold.json").write_bytes(b"{}")
    plan = dict(schema_version=1, candidate_id="c1", hypothesis="fixture", expected_metrics=["tpot_ms"],
                validation_plan="fixture", files=["engine/run.cc"])
    return baseline, root / "candidate", plan, ["engine/"], {"engine/run.cc": "new\r\nlast"}, snapshot(baseline)


class WorkspaceTests(unittest.TestCase):
    def test_preserves_baseline_and_exact_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = fixture(Path(tmp))
            space = stage_candidate(*args)
            self.assertEqual((space.source / "engine/run.cc").read_bytes(), b"new\r\nlast")
            self.assertEqual(space.patch.read_bytes(), b"--- a/engine/run.cc\n+++ b/engine/run.cc\n"
                             b"@@ -1,2 +1,2 @@\n-old\r\n+new\r\n last\n\\ No newline at end of file\n")
            self.assertEqual(snapshot(space.rollback()), args[-1])
            with self.assertRaises(FileExistsError):
                stage_candidate(*args)
            (space.source / "threshold.json").write_bytes(b"tampered")
            with self.assertRaises(ContractError):
                space.verify()
            self.assertEqual(snapshot(space.rollback()), args[-1])

    def test_not_admitted_before_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline, scratch, plan, allowed, edits, frozen = fixture(Path(tmp))
            for extra in ("threshold.json", "../baseline/engine/run.cc", "ENGINE/RUN.cc"):
                with self.assertRaises(ContractError):
                    stage_candidate(baseline, scratch, plan, allowed, {**edits, extra: "x"}, frozen)
            with self.assertRaises(ContractError):
                stage_candidate(baseline, baseline / "copy", plan, allowed, edits, frozen)
            self.assertFalse(scratch.exists())
