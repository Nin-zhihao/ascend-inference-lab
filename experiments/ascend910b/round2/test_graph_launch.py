import json
import unittest

from graph_launch import launch_plan


def config(plan, flag):
    argv = plan["argv"]
    return json.loads(argv[argv.index(flag) + 1])


class GraphLaunchTests(unittest.TestCase):
    def test_mtp2_all_intermediate_batches_and_expansion(self):
        for n, expected in [(4, [3, 6, 9, 12]), (16, list(range(3, 49, 3))),
                            (24, list(range(3, 73, 3))), (32, list(range(3, 97, 3)))]:
            with self.subTest(batch=n):
                plan = launch_plan(n, 2, 4096, "FULL_DECODE_ONLY")
                cfg = config(plan, "--compilation-config")
                self.assertEqual(cfg["cudagraph_capture_sizes"], expected)
                self.assertEqual(cfg["max_cudagraph_capture_size"], expected[-1])
                self.assertEqual([row["verify_tokens"] for row in plan["target_uniform_verify"]], expected)
                self.assertIsNone(plan["observed_capture_and_replay"])

    def test_no_mtp_and_mtp1(self):
        for k, expected in ((0, [1, 2, 3, 4]), (1, [2, 4, 6, 8])):
            plan = launch_plan(4, k, 32, "FULL_DECODE_ONLY")
            self.assertEqual(config(plan, "--compilation-config")["cudagraph_capture_sizes"], expected)
            self.assertEqual("--speculative-config" in plan["argv"], bool(k))

    def test_token_limit(self):
        with self.assertRaisesRegex(ValueError, "needs 48 tokens"):
            launch_plan(16, 2, 47, "FULL_DECODE_ONLY")
        launch_plan(16, 2, 48, "FULL_DECODE_ONLY")

    def test_target_and_draft_eager_are_independent(self):
        draft_only = launch_plan(4, 2, 32, "FULL_DECODE_ONLY", True)
        self.assertTrue(config(draft_only, "--speculative-config")["enforce_eager"])
        self.assertNotIn("--enforce-eager", draft_only["argv"])
        eager = launch_plan(4, 2, 32, "NONE")
        self.assertIn("--enforce-eager", eager["argv"])
        self.assertNotIn("cudagraph_capture_sizes", config(eager, "--compilation-config"))

    def test_optional_draft_coverage_preserves_target_table(self):
        plan = launch_plan(4, 2, 32, "FULL_DECODE_ONLY", cover_draft_decode=True)
        self.assertEqual([item['verify_tokens'] for item in plan['target_uniform_verify']], [3, 6, 9, 12])
        self.assertEqual(plan['draft_decode_capture_targets'], [1, 2, 3, 4])
        self.assertEqual(config(plan, '--compilation-config')['cudagraph_capture_sizes'], [1, 2, 3, 4, 6, 9, 12])
        with self.assertRaises(ValueError):
            launch_plan(4, 2, 32, 'FULL_DECODE_ONLY', draft_eager=True, cover_draft_decode=True)


if __name__ == "__main__":
    unittest.main()
