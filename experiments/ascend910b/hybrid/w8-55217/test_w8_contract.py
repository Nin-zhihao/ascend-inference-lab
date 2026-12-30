import copy,json,sys,unittest
from pathlib import Path
from w8_contract import validate_w8

class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers=[json.loads(line) for line in Path(sys.argv_input).read_text().splitlines()];assert {r['layer'] for r in cls.layers}==set(range(40))
    def descriptor(self,r):return {n:dict(d,storage_offset=0) for n,d in r['fields'].items()}
    def test_recorded_40_layers(self):
        for r in self.layers:self.assertEqual(sum(validate_w8((r['scheme'],r['scheme']),self.descriptor(r),128)),3164160)
    def test_incompatible_descriptors(self):
        r=self.layers[0];ref=self.descriptor(r);scheme=(r['scheme'],)*2
        for key,value in [('shape',[256,1024,2048]),('format',2),('dtype','torch.uint8'),('storage_offset',1),('stride',[2097152,1,2048]),('storage_bytes',536870911)]:
            with self.subTest(key=key):
                d=copy.deepcopy(ref);d['w13_weight'][key]=value
                with self.assertRaises(ValueError):validate_w8(scheme,d,128)
        for extra in ('w2_scale_bias','w13_scale_bias'):
            with self.assertRaises(ValueError):validate_w8(scheme,dict(ref,**{extra:{}}),128)
        for bad in (0,-1,256):
            with self.assertRaises(ValueError):validate_w8(scheme,ref,bad)
        with self.assertRaises(ValueError):validate_w8((r['scheme'],'ModelSlimW4A8Int8MoE'),ref,128)
        d=dict(ref);d.pop('w2_weight_offset');self.assertRaises(ValueError,validate_w8,scheme,d,128)
if __name__=='__main__':sys.argv_input=sys.argv.pop(1);unittest.main()
