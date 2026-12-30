import importlib.util
from pathlib import Path
import unittest


module_path = (Path(__file__).resolve().parents[3] / 'references/vllm-ascend-v030'
               / 'vllm_ascend/expert_offload/fallback.py')
spec = importlib.util.spec_from_file_location('fallback', module_path)
fallback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fallback)


class DemandFallbackTests(unittest.TestCase):
    def test_runs_preserve_logical_indices_and_dont_bridge_gaps(self):
        self.assertEqual(fallback.fallback_runs([7, 5, 5, 2, 1, 0, 6], {1}, 8),
                         [(0, 1), (2, 3), (5, 8)])

    def test_reuse_empty_and_full_routes(self):
        copies = []
        valid = set()
        self.assertEqual(fallback.refill_fallback([], valid, 4, copies.append), (0, 0))
        self.assertEqual(fallback.refill_fallback([0, 2, 2], valid, 4, copies.append), (2, 2))
        self.assertEqual(fallback.refill_fallback([2, 0], valid, 4, copies.append), (0, 0))
        self.assertEqual(fallback.refill_fallback(range(4), valid, 4, copies.append), (2, 2))
        self.assertEqual(valid, {0, 1, 2, 3})
        self.assertEqual(copies, [[(0, 1), (2, 3)], [(1, 2), (3, 4)]])

    def test_failed_field_never_publishes_and_invalidates_prior_rows(self):
        valid = {0, 2}

        def partial_copy(runs):
            self.assertEqual(valid, {0, 2})
            self.assertEqual(runs, [(1, 2), (3, 4)])
            raise RuntimeError('simulated copy failure')

        with self.assertRaises(RuntimeError):
            fallback.refill_fallback([1, 2, 3], valid, 4, partial_copy)
        self.assertEqual(valid, set())
        self.assertEqual(fallback.refill_fallback([2], valid, 4, lambda _: None), (1, 1))

    def test_bad_id_fails_before_copy(self):
        for route in ([1, -1], [0, 4]):
            with self.assertRaises(ValueError):
                fallback.refill_fallback(route, {1}, 4, lambda _: self.fail('invalid route copied'))

    def test_coalescing_leaves_large_weight_ranges_exact(self):
        runs = [(1, 2), (4, 6)]
        self.assertEqual(fallback.field_copy_runs(runs, 4096, 256, 'load_all'), ((0, 256),))
        self.assertEqual(fallback.field_copy_runs(runs, 2048, 256, 'reuse_all'), ())
        self.assertEqual(fallback.field_copy_runs(runs, 4096, 256, 'selected'), runs)
        for policy in ('load_all', 'reuse_all'):
            self.assertEqual(fallback.field_copy_runs(runs, 2**20, 256, policy), runs)
