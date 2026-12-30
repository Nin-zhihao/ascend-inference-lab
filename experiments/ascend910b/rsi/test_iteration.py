import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from rsi.iteration import IterationState

STEPS = ("preflighted", "baseline-ready", "profiled", "diagnosed", "candidate-ready", "build-passed",
         "correctness-passed", "measuring", "device-run-complete", "adjudicated", "promoted-for-review")


def ready(stage="measuring", budget=1):
    state = IterationState("fixture", budget_runs=budget, evidence_ref="test/fixture")
    for step in STEPS:
        state.transition(step)
        if step == stage:
            return state
    raise AssertionError(stage)


class StateTests(unittest.TestCase):
    def test_smoke_can_neither_repeat_nor_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = ready("baseline-ready", budget=2)
            state.transition("smoke-running")
            runner = Mock(return_value={"status": "ok"})
            state.dispatch(path, "smoke", runner)
            restored = IterationState.load(path)
            with self.assertRaises(RuntimeError):
                restored.dispatch(path, "again", runner)
            runner.assert_called_once()
            state.transition("smoke-verified")
            for step in ("measuring", "candidate-ready", "promoted-for-review"):
                with self.assertRaises(ValueError):
                    state.transition(step)

    def test_terminal_states_do_not_restart(self):
        for stage, stop in (("candidate-ready", "build-failed"), ("build-passed", "correctness-failed"),
                            ("preflighted", "cancelled"), ("measuring", "protection-stop"),
                            ("profiled", "missing-evidence"), ("adjudicated", "no-progress"),
                            ("adjudicated", "promoted-for-review")):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as tmp:
                state = ready(stage)
                state.transition(stop, "fixture reason")
                path = Path(tmp) / "state.json"
                state.save(path)
                restored = IterationState.load(path)
                self.assertEqual(restored, state)
                with self.assertRaises(ValueError):
                    restored.consume_run()
                with self.assertRaises(ValueError):
                    restored.transition("measuring")

    def test_pre_dispatch_checkpoint_and_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = ready()

            def stopped():
                self.assertEqual(IterationState.load(path).status, "interrupted")
                return dict(status="stopped", reason="temperature")

            with self.assertRaisesRegex(RuntimeError, "temperature"):
                state.dispatch(path, "run1", stopped)
            self.assertEqual(IterationState.load(path).status, "protection-stop")
            for expired in (True, False):
                state = ready(budget=1 if expired else 0)
                if expired:
                    state.deadline_epoch = 1
                runner = Mock()
                with self.assertRaises(RuntimeError):
                    state.dispatch(path, "run2", runner)
                runner.assert_not_called()
                self.assertEqual(IterationState.load(path).status, "budget-exhausted")
