from pathlib import Path
import tempfile
import unittest

from rsi.adapters import read_json
from rsi.contracts import canonical_digest, ContractError
from rsi.evidence import EvidenceBundle
from rsi.paired import CELLS, compare, run_pairs
from rsi.test_iteration import ready


def policy():
    return dict(identity=dict(framework="sglang", mode="graph", source_schema="sglang.w8_service_cell/v1",
                              model_id="fixture", target_id="fixture-910b4", contract_digest="a" * 64),
                baseline_sha="b" * 64, candidate_sha="c" * 64, rounds=3, noise_fraction=.02, alpha=.125,
                screen={k: canonical_digest(["screen", k]) for k in CELLS},
                confirm={k: canonical_digest(["confirm", k]) for k in CELLS})


def sample(request, gain=1.2):
    run_id = canonical_digest(request)[:16]
    n, goal, c = map(int, request["cell_id"].replace("c", "").split("-"))
    throughput = 100 * (gain if request["arm"] == "B" else 1)
    return dict(request, **policy()["identity"], status="ok", run_id=run_id, evidence_ref="raw/" + run_id,
                scope="formal", passed=True, guard_passed=True, failed=0, valid=80, attempted=80,
                cell=dict(input_tokens=n, output_tokens=goal, concurrency=c, requests=80),
                observed=dict(steps=10, graph_steps=10, decode_rows={str(c): 10}), fallback_count=0,
                peak_hbm_bytes=1000, peak_rss_bytes=2000, output_population_sha="d" * 64,
                wall_s=80*goal/throughput, output_tokens_s=throughput,
                metrics={k: dict(p95=1) for k in ("ttft_s", "tpot_ms", "e2e_s")})


class PairedTests(unittest.TestCase):
    def test_qualification_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ready(budget=48)
            bundle = EvidenceBundle(tmp, "task", state.iteration_id)
            plan = policy()
            bundle.write_json("correctness/passed.json", dict(artifact_digest="sha256:" + plan["candidate_sha"]))
            result = run_pairs(state, bundle, plan, canonical_digest(plan), sample)
            rows = [read_json(p) for p in sorted((bundle.path / "runs").glob("*.json"))]
            self.assertEqual(len(rows), 48)
            self.assertEqual("".join(r["arm"] for r in rows[:6]), "ABBAAB")
            self.assertEqual(result["verdict"], "eligible-for-review")
            self.assertEqual(state.status, "adjudicated")
            iterator = iter(rows)
            self.assertEqual(compare(plan, lambda request: next(iterator)), result)

    def test_noise_regression_confirmation_and_order(self):
        for gain in (lambda r: 1.01, lambda r: .94 if r["cell_id"] == CELLS[-1] else 1.2,
                     lambda r: 1.01 if r["phase"] == "confirm" else 1.2,
                     lambda r: 1.01 if r["pair"] == 1 else 1.25,
                     lambda r: 1.2 if (r["cell_id"] in CELLS[:2]) == (r["phase"] == "screen") else 1.0):
            verdict = compare(policy(), lambda r: sample(r, gain(r)))
            self.assertEqual(verdict["verdict"], "rejected")
        plan = policy()
        self.assertNotIn("confirm", compare(plan, lambda r: sample(r, 1.01))["stages"])
        for bad in (dict(mode="eager"), dict(framework="vllm-ascend"), dict(run_id="duplicate"),
                    dict(arm="B"), dict(scope="quick"), dict(fallback_count=1), dict(guard_passed=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(plan, lambda r: {**sample(r), **bad})
        with self.assertRaises(ContractError):
            compare(dict(plan, confirm=plan["screen"]), sample)
