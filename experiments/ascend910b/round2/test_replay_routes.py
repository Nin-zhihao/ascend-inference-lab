import unittest

from replay_routes import replay


def step(*experts, layer=0, phase="decode"):
    return {"experts": experts, "layer": layer, "phase": phase, "num_experts": 6, "expert_bytes": 10}


class ReplayTests(unittest.TestCase):
    def test_batch_lifetime_duplicates_and_overflow(self):
        rows = [step(0, 1, 0), step(1, 2, 3, phase="prefill"), step(1, 4), step(1, 4)]
        result = replay(rows, 2, "lru")
        self.assertEqual(result["prefill"]["legacy_h2d_bytes"], 60)
        self.assertEqual(result["prefill"]["demand_h2d_bytes"], 30)
        self.assertEqual(result["decode"]["unique_demand"], 6)
        self.assertEqual(result["decode"]["demand_h2d_bytes"], 30)
        self.assertEqual(result["decode"]["hits"], 3)

    def test_belady_evicts_farther_next_use(self):
        rows = [step(i) for i in (0, 1, 2, 0, 2, 1)]
        self.assertEqual(replay(rows, 2, "belady")["decode"]["misses"], 4)
        self.assertEqual(replay(rows, 2, "lru")["decode"]["misses"], 5)

    def test_hot_prefix_rewarms_slots_and_tracks_repeated_fallback(self):
        cold = [step(0), step(0, 1, phase='prefill'), step(0, 1, phase='prefill', layer=1)]
        hot = [step(0), step(0, 1, phase='prefill')]
        result = replay(hot, 2, 'lru', prefix=cold)
        self.assertEqual(result['decode']['hits'], 1)
        self.assertEqual(result['decode']['demand_h2d_bytes'], 0)
        self.assertEqual(result['prefill']['repeat_demand_h2d_bytes'], 20)

    def test_layers_independent_and_training_required(self):
        rows = [step(0), step(0, layer=1), step(0)]
        with self.assertRaisesRegex(ValueError, "separate training"):
            replay(rows, 1, "fixed_hot", training=rows[:])
        self.assertEqual(replay(rows, 1, "fixed_hot", training=[step(1)])["decode"]["hits"], 1)
