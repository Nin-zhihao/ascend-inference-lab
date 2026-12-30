from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from rsi.contracts import canonical_digest, ContractError
from rsi.evidence import EvidenceBundle
from rsi.gates import correctness_gate, gated_measurement
from rsi.test_iteration import ready
from rsi.test_workspace import fixture
from rsi.workspace import stage_candidate


EXPECTED = dict(output="answer", token_ids=[2, 3], logits=[[.42, .38]], routes=[[2, 4]], state=[.1, .8])
REFERENCE = dict(tolerances=dict(output=0, token_ids=0, logits=.001, routes=0, state=.001),
                 cases=[dict(input_sha="a" * 64, shape=[1, 8], operator="layer0", expected=EXPECTED)])


class GateTests(unittest.TestCase):
    def test_first_difference_keeps_runner_closed(self):
        for key, change in (("build", None), ("output", "wrong"), ("token_ids", [2, 4]), ("routes", [[4, 2]]),
                            ("logits", [[.42, .4]]), ("state", [.1]), ("ok", None)):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                state = ready("candidate-ready")
                space = stage_candidate(*fixture(root))
                bundle = EvidenceBundle(root, "test", state.iteration_id)
                artifact = space.source / "engine/run.cc"
                build = Mock(return_value=(1, None) if key == "build" else (0, artifact))
                evaluate = Mock(return_value={**EXPECTED, key: change})
                measure = Mock()
                gated_measurement(state, bundle, space, REFERENCE, canonical_digest(REFERENCE),
                                  build=build, evaluate=evaluate, measure=measure)
                if key == "ok":
                    measure.assert_called_once()
                    continue
                measure.assert_not_called()
                if key == "build":
                    evaluate.assert_not_called()
                    self.assertEqual(state.status, "build-failed")
                else:
                    self.assertEqual(state.status, "correctness-failed")
                    self.assertIn(key, state.stop_reason)
                    self.assertTrue((bundle.path / "correctness/case-0.json").exists())

    def test_incomplete_and_nonfinite_data(self):
        for bad in ([float("nan")], [], [True], [float("inf")]):
            self.assertFalse(correctness_gate({"state": [1]}, {"state": bad}, {"state": 0})["passed"])
        with self.assertRaises(ContractError):
            correctness_gate({}, {}, {})
