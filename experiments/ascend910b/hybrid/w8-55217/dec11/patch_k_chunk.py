"""Apply bounded CPU route chunk knob to exactly the calibrated K source."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();a='        for start in range(0,len(x),32):\n            xx=x[start:start+32];ii=ids[start:start+32];ww=weights[start:start+32];';assert s.count(a)==1
s=s.replace(a,'''        chunk=self.route_chunk
        for start in range(0,len(x),chunk):
            xx=x[start:start+chunk];ii=ids[start:start+chunk];ww=weights[start:start+chunk];''');needle='        self.cpu,rankings,self.dispatch=_SHARED;';assert s.count(needle)==1;s=s.replace(needle,'''        self.route_chunk=int(os.environ.get('STRATA_K_ROUTE_CHUNK','32'))
        if self.route_chunk not in (32,64,128,256): raise ValueError('unsupported STRATA_K_ROUTE_CHUNK')
'''+needle);p.write_text(s)
