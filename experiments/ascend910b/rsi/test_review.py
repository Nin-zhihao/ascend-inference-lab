import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rsi.contracts import canonical_digest, ContractError
from rsi.evidence import EvidenceBundle
from rsi.gates import gated_measurement
from rsi.paired import FASTPATH, finalize, run_pairs
from rsi.test_gates import EXPECTED, REFERENCE
from rsi.test_iteration import ready
from rsi.test_paired import policy, sample
from rsi.test_workspace import fixture
from rsi.workspace import stage_candidate


class ReviewTests(unittest.TestCase):
    def test_offline_end_to_end(self):
        for gain in (1.2, 1.01):
            with self.subTest(gain=gain), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                args = fixture(root)
                space = stage_candidate(*args)
                plan = policy()
                artifact = space.source / "engine/run.cc"
                plan["candidate_sha"] = EvidenceBundle.digest(artifact)
                frozen = dict(source_sha=space.baseline_sha, policy_sha=canonical_digest(plan),
                              reference_sha=canonical_digest(REFERENCE), fastpath_sha=EvidenceBundle.digest(
                                  Path(__file__).resolve().parents[3] / FASTPATH))
                baseline = EvidenceBundle(root, "task", "baseline-1")
                baseline.write_json("contract.json", frozen)
                baseline.seal(target_id="fixture-910b4", candidate_id="base", status="baseline", reason="fixture")
                state = ready("candidate-ready", budget=48)
                bundle = EvidenceBundle(root, "task", state.iteration_id)
                bundle.write_json("candidate.json", args[2])

                def measure(artifact, state, path):
                    return run_pairs(state, bundle, plan, frozen["policy_sha"], lambda req: sample(req, gain))

                gated_measurement(state, bundle, space, REFERENCE, frozen["reference_sha"],
                                  build=lambda source: (0, artifact), evaluate=lambda *_: EXPECTED, measure=measure)
                with patch.object(EvidenceBundle, "digest", return_value="wrong"), self.assertRaises(ContractError):
                    finalize(state, bundle, baseline.run_id, space)
                decision = finalize(state, bundle, baseline.run_id, space)
                self.assertEqual(decision["promotion"], "manual-review-only" if gain == 1.2 else "none")
                records = bundle.restore()["artifacts"]
                self.assertEqual(decision["acceptance"]["path"], FASTPATH)
                self.assertEqual(decision["evidence_dir"], "task/fixture")
                self.assertEqual(hashlib.sha256(records[decision["diff"]]["diff"].encode()).hexdigest(), space.patch_sha)
                self.assertEqual(decision["stages"], records["comparison.json"]["stages"])
                self.assertEqual(space.rollback(), args[0].resolve())
