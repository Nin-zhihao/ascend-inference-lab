from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();key="        self.initialized_hot=False";assert s.count(key)==1
s=s.replace(key,"""        self.hot_mode=os.environ.get('STRATA_H_HOT_PROJECTION','compact')
        if self.hot_mode not in ('compact','fixed','graph') or (self.hot_mode!='compact' and not (self.joint and self.return_mode=='H1' and self.policy=='H')):
            raise ValueError('fixed hot projection requires calibrated H1 on eager service')
        self.hot_cache={}
"""+key)
key='            hot_rows = native_hot_rows(x,slot,self.fields)';assert s.count(key)==1
s=s.replace(key,"""            if getattr(self, 'hot_mode', 'compact') == 'compact' or len(x) not in (1,4,8,16):
                hot_rows = native_hot_rows(x,slot,self.fields)
            else:
                from .hot_projection_w8 import HotProjection
                # At most four bounded decode buckets per layer. The parent keeps
                # fixed slot storage and owns allocation/eviction on this stream.
                if len(x) not in self.hot_cache:
                    self.hot_cache[len(x)] = HotProjection(x,slot,self.fields)
                hot_rows = self.hot_cache[len(x)].run(x,slot,self.hot_mode=='graph')""");p.write_text(s)
