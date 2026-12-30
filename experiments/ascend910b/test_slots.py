"""Exercise failure atomicity and protected experts without a device stack."""
import importlib.util
import pathlib
import sys
import unittest

path=pathlib.Path(__file__).resolve().parents[2]/'references/vllm-ascend-v030/vllm_ascend/expert_offload/slots.py'
spec=importlib.util.spec_from_file_location('offload_slots_under_test',path)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)


class SlotTests(unittest.TestCase):
    def test_protect_hits_and_load_each_unique_miss_once(self):
        slots=module.SynchronousExpertSlots(3,20)
        calls=[]
        slots.stage([3,7],lambda e,s:calls.append((e,s)))
        first=list(slots.owners)
        mapping,misses=slots.stage([7,10,10,12],lambda e,s:calls.append((e,s)))
        self.assertEqual(misses,2)
        self.assertEqual(mapping[7],first.index(7))
        self.assertEqual(set(slots.owners),{7,10,12})
        self.assertEqual(len(calls),4)

    def test_failed_copy_invalidates_all_overwritten_slots(self):
        slots=module.SynchronousExpertSlots(3,20)
        slots.stage([1,2,3],lambda e,s:None)
        def copy(expert,slot):
            if expert==5:raise RuntimeError('injected partial-field failure')
        with self.assertRaises(RuntimeError):slots.stage([2,4,5],copy)
        self.assertEqual(slots.owners,[None,2,None])
        mapping,count=slots.stage([2,4,5],lambda e,s:None)
        self.assertEqual(count,2)
        self.assertEqual(set(mapping),{2,4,5})

    def test_overflow_fails_without_changing_mapping(self):
        slots=module.SynchronousExpertSlots(2,20)
        slots.stage([1,2],lambda e,s:None)
        with self.assertRaises(module.ExpertCapacityError):slots.stage([1,2,3],lambda e,s:self.fail())
        self.assertEqual(slots.owners,[1,2])

    def test_empty_and_invalid_ids(self):
        slots=module.SynchronousExpertSlots(2,20)
        self.assertEqual(slots.stage([],lambda e,s:self.fail()),({},0))
        for ids in [[-1],[20]]:
            with self.assertRaises(ValueError):slots.stage(ids,lambda e,s:self.fail())

    def test_reuses_recent_expert_and_evicts_least_recent(self):
        slots=module.SynchronousExpertSlots(3,20)
        slots.stage([1,2,3],lambda e,s:None)
        slots.stage([1],lambda e,s:self.fail())
        slots.stage([4],lambda e,s:None)
        self.assertEqual(set(slots.owners),{1,3,4})


if __name__=='__main__':unittest.main()
