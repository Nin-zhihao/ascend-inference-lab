import unittest
from eager_slots_w8 import EagerSlots,split_waves
class SlotsTest(unittest.TestCase):
    def test_overflow_repeats_and_eviction(self):
        ids=[0,1,1,2,-1,0,3,3];waves=split_waves(ids,2,4);s=EagerSlots(2);mem={};seen=[];old=None
        for wave in waves:
            lease=s.acquire(wave.experts,lambda f,e,v:mem.update({(f,v):e}),lambda:None);s.validate(lease)
            for i in wave.routes:
                self.assertEqual([mem[f,lease[ids[i]][0]] for f in range(6)],[ids[i]]*6);seen.append(i)
            old=old or lease
        self.assertEqual(seen,[0,1,2,3,5,6,7]);self.assertRaises(RuntimeError,s.validate,old)
    def test_partial_and_async_failures(self):
        for when in range(7):
            s=EagerSlots(1); old=s.acquire([1],lambda *_:None,lambda:None)
            def maybe(i):
                if i==when:raise OSError('injected')
            with self.assertRaises(OSError):s.acquire([2],lambda f,e,v:maybe(f),lambda:maybe(6))
            self.assertEqual(s.owners,[None]);self.assertRaises(RuntimeError,s.validate,old);self.assertRaises(RuntimeError,s.acquire,[2],lambda *_:None,lambda:None)
    def test_prefill_to_decode_with_swaps_and_sparse_last_wave(self):
        s=EagerSlots(4);physical={};copies=[]
        def write(j,e,v):physical[v,j]=e;copies.append((v,j))
        first=s.acquire([1,0,9,3],write,lambda:None)
        lease=s.install_at({0:0,1:1,3:3},write,lambda:None)
        self.assertRaises(RuntimeError,s.validate,first);s.validate(lease)
        self.assertEqual(s.owners,[0,1,9,3]);copies.clear()
        last=s.install_at({4:0,6:2},write,lambda:None);s.validate(last)
        self.assertEqual(len(copies),12);copies.clear()
        current=s.acquire([4,1,6,3],write,lambda:None);s.validate(current)
        self.assertFalse(copies)
        for e,(v,_) in current.items():self.assertEqual([physical[v,j] for j in range(6)],[e]*6)
        s.install_at({6:1},write,lambda:None);self.assertEqual(s.owners,[4,6,None,3]);self.assertRaises(RuntimeError,s.validate,last)
    def test_fixed_placement_failure_never_publishes(self):
        for failure in range(7):
            s=EagerSlots(2);old=s.acquire([1,2],lambda *_:None,lambda:None)
            def check(j):
                self.assertEqual(s.owners,[None,None]);self.assertRaises(RuntimeError,s.validate,old)
                if j==failure:raise OSError('injected')
            with self.assertRaises(OSError):s.install_at({2:0,1:1},lambda j,e,v:check(j),lambda:check(6))
            self.assertRaises(RuntimeError,s.install_at,{3:1},lambda *_:None,lambda:None)
if __name__=='__main__':unittest.main()
