"""Install one opt-in CPU activation path atop the weight-first candidate."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();tag='        self.store=ExpertStore(path);';assert s.count(tag)==1;s=s.replace(tag,"        self.native_swiglu=None\n        if os.environ.get('STRATA_K_NATIVE_SWIGLU')=='1':\n            from .w8_swiglu_910b import NativeSwiGLU\n            if not self.weight_first or os.environ.get('STRATA_K_ROUTER_INPUT')!='1':raise ValueError('calibrated W8 activation requires corrected router and projections')\n            self.native_swiglu=NativeSwiGLU()\n"+tag);before='            row,rank=loc;g,u=self.project(q[row],sc[row],pack[0]).float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(g)*u);return row,rank,self.project(aq,asc,pack[1])';after='''            row,rank=loc; gu=self.project(q[row],sc[row],pack[0])
            if self.native_swiglu is not None:aq,asc=self.native_swiglu(gu)
            else:
                g,u=gu.float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(g)*u)
            return row,rank,self.project(aq,asc,pack[1])''';assert s.count(before)==1;p.write_text(s.replace(before,after))
