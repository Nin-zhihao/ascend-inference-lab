import unittest

from ready_cold_plan import Partition, partition_groups


class ReadyColdPlanTests(unittest.TestCase):
    def test_zeros_and_duplicate_expert_rows_keep_dispatch_order(self):
        ready, cold = partition_groups([0, 3, 2, 0, 4, 1, 0], {1, 3, 4})
        self.assertEqual(ready, Partition((1, 4), (3, 4), ((0, 3), (5, 9))))
        self.assertEqual(cold, Partition((2, 5), (2, 1), ((3, 5), (9, 10))))
        positions = [i for side in (ready, cold) for a, b in side.spans for i in range(a, b)]
        self.assertEqual(sorted(positions), list(range(10)))

    def test_single_partition_folds_all_adjacent_spans(self):
        all_ready, empty = partition_groups([4, 0, 7], {0, 2})
        self.assertEqual(all_ready, Partition((0, 2), (4, 7), ((0, 11),)))
        self.assertEqual(empty, Partition((), (), ()))

    def test_invalid_shape_fails_before_planning(self):
        with self.assertRaises(ValueError):
            partition_groups([0, -1], set())
        with self.assertRaises(ValueError):
            partition_groups([1], {1})

    def test_ready_order_matches_physical_slots_and_scatter_restores_rows(self):
        ready, cold = partition_groups([0, 3, 2, 0, 4, 1, 0], {1, 4}, ready_slots={1: 7, 4: 2})
        self.assertEqual(ready, Partition((4, 1), (4, 3), ((5, 9), (0, 3))))
        rows = list(range(10))
        restored = [None] * 10
        for side in (ready, cold):
            sorted_for_gmm = [v for a, b in side.spans for v in rows[a:b]]
            offset = 0
            for a, b in side.spans:
                restored[a:b] = sorted_for_gmm[offset:offset + b - a]
                offset += b - a
        self.assertEqual(restored, rows)
        with self.assertRaises(ValueError):
            partition_groups([1, 1], {0, 1}, ready_slots={0: 2, 1: 2})
