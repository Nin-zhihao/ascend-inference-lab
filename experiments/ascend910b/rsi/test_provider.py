import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from rsi.contracts import ContractError, canonical_digest
from rsi.evidence import EvidenceBundle
from rsi.probe_cannbot import inventory
from rsi.providers import CANNBotProvider


class ProviderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.name = "model-infer-optimize/workflows/optimize-workflow.md"
        self.workflow = self.root / ".cannbot/plugins" / self.name
        self.workflow.parent.mkdir(parents=True)
        self.workflow.write_text("fixture", encoding="utf-8")
        self.revision = inventory(self.root)["workflows"][self.name]
        self.host = Mock()
        self.provider = CANNBotProvider(self.root, self.name, self.revision, "9.0.0", self.host, 2)
        self.context = dict(target=dict(architecture="910B4", container_cann="9.0.0"),
                            observations={"host_wait_fraction": .2}, allowed_paths=["src/engine"],
                            knowledge=[], layer="runtime", current_diff="", ssh_config="secret")

    def test_capability_probe(self):
        self.assertEqual(self.provider.probe("910C").state, "unsupported-architecture")
        self.host.assert_not_called()
        self.host.side_effect = TimeoutError()
        self.assertEqual(self.provider.probe("910B4").state, "timeout")
        self.assertEqual(self.host.call_args.args[1], 2)
        self.host.side_effect = OSError()
        self.assertEqual(self.provider.probe("910B4").state, "unavailable")
        self.host.side_effect = lambda req, timeout: dict(req, state="supported", cann="other")
        self.assertEqual(self.provider.probe("910B4").state, "unavailable")
        self.host.side_effect = lambda req, timeout: dict(req, state="supported")
        self.assertEqual(self.provider.probe("910B4").state, "supported")
        self.workflow.write_text("changed", encoding="utf-8")
        self.assertEqual(self.provider.probe("910B4").state, "unavailable")
        with self.assertRaises(ContractError):
            self.provider.propose(self.context)

    def test_only_scoped_plans_leave_provider(self):
        plan = dict(schema_version=1, candidate_id="c", hypothesis="host wait", expected_metrics=["tpot_ms"],
                    validation_plan="paired", risk="medium", files=["src/engine/a.cc"], evidence_refs=["r/trace"])
        self.host.side_effect = lambda req, timeout: dict(req, state="supported", proposal=plan)
        result = self.provider.propose(self.context)
        self.assertEqual(result["provider_version"], self.revision)
        self.assertNotIn("secret", json.dumps(self.host.call_args.args[0]))
        for path in ("src/engine/../../benchmark.py", "src/engine-other/file.cc"):
            plan["files"] = [path]
            with self.assertRaises(ContractError):
                self.provider.propose(self.context)
        plan.update(files=["src/engine/a.cc"], shell="command")
        with self.assertRaises(ContractError):
            self.provider.propose(self.context)

    def test_prompt_and_sources_are_recoverable_without_cross_arch_promotion(self):
        target = self.context["target"]
        target.update(framework="sglang", mode="eager", model_id="w8", stack_digest="stack", workload_digest="w")
        for architecture in ("910B4", "910C", "950"):
            self.context["knowledge"].append(dict(schema_version=1, knowledge_id=architecture, claim="test",
                applicability={**target, "architecture": architecture}, status="verified",
                evidence_refs=[architecture + "/decision.json"]))
        plan = dict(schema_version=1, candidate_id="c", hypothesis="host wait", expected_metrics=["tpot_ms"],
                    validation_plan="paired", risk="medium", files=["src/engine/a.cc"], evidence_refs=["r/trace"])
        self.host.side_effect = lambda req, timeout: dict(req, state="supported", proposal=plan)
        bundle = EvidenceBundle(self.root, "task", "run")
        result = self.provider.propose(self.context, bundle=bundle)
        bundle.seal(target_id="910B4", candidate_id="c", status="stopped", reason="fixture only")
        saved = bundle.restore()["artifacts"]
        prompt = saved["provider/context.json"]
        self.assertEqual(saved["candidate.json"], result)
        self.assertEqual(prompt["context"], self.host.call_args.args[0]["context"])
        self.assertEqual(canonical_digest(prompt["context"]), result["context_digest"])
        self.assertEqual(prompt["provider_version"], self.revision)
        self.assertEqual(prompt["workflow"], self.name)
        knowledge = prompt["context"]["knowledge"]
        self.assertEqual([k["knowledge_id"] for k in knowledge["verified"]], ["910B4"])
        self.assertEqual([k["architecture"] for k in knowledge["reference_only"]], ["910C", "950"])
        self.assertTrue(all(k["status"] == "reference-only" for k in knowledge["reference_only"]))
        self.assertNotIn("secret", json.dumps(saved))
