import unittest
from dataclasses import asdict,replace
from hybrid_policy_w8 import Signal,FrozenSelector,freeze
class Test(unittest.TestCase):
    def setUp(self):self.signal=Signal(8,4,2,128,4,'bw0','ov1')
    def paired(self):return [dict(split='tune',fixture_sha=str(i),step=1,layer=0,actual_backend=w,verified_output=True,signal=asdict(self.signal),samples_us=[cost]*100,measured_switch_us=4.) for i in range(3) for w,cost in [('P',20.),('H',14.)]]
    def test_select(self):
        selector=FrozenSelector(freeze(self.paired()));self.assertEqual(selector.choose(self.signal,'P'),('H','measured-saving'));self.assertEqual(selector.choose(replace(self.signal,free_workers=0))[0],'P');self.assertEqual(selector.choose(replace(self.signal,cold_routes=0,unique_cold=0))[0],'hot');self.assertEqual(selector.choose(replace(self.signal,rows=16))[1],'unmeasured')
    def test_mismatch_and_holdout(self):
        rows=self.paired();rows[-1]['split']='heldout';self.assertRaises(ValueError,freeze,rows);rows[-1]['split']='tune';rows[-1]['fixture_sha']='different';self.assertRaises(ValueError,freeze,rows)
    def test_hysteresis_insufficient(self):
        rows=self.paired();rows[-1]['measured_switch_us']=7;self.assertEqual(FrozenSelector(freeze(rows)).choose(self.signal,'P')[1],'hysteresis');self.assertFalse(freeze(rows[:2]))
if __name__=='__main__':unittest.main()
