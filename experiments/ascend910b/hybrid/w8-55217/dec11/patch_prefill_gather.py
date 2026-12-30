"""Add opt-in gather for uncaptured prefill with more routes than slots but few distinct IDs."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();key="        self.gather_prefill = os.environ.get('STRATA_W8_GATHER_WAVE','0') == '1'";assert s.count(key)==1
s=s.replace(key,key+"\n        self.gather_small_prefill = os.environ.get('STRATA_W8_GATHER_SMALL_PREFILL','0') == '1'\n        if self.gather_small_prefill and not self.gather_prefill:\n            raise ValueError('small prefill gather requires the registered gather backend')")
a='''            lease=self.ctl.acquire(distinct,copy,torch.npu.synchronize);self.ctl.validate(lease)
            remap=torch.tensor([lease[e][0] for e in flat],dtype=torch.int32,device=x.device).view_as(ids)''';assert s.count(a)==1;s=s.replace(a,'''            if self.gather_small_prefill:
                # Host fallback above has invalidated both tables. Dense slots follow
                # first appearance, exactly the initial empty fallback placement.
                count = len(distinct)
                owner = {expert: slot for slot, expert in enumerate(distinct)}
                self.src[:count].copy_(torch.tensor(distinct, dtype=torch.int32))
                self.dst[:count].copy_(torch.arange(count, dtype=torch.int32))
                self.cnt.fill_(count)
                compact_page_in(self.hosts, self.slots, self.widths, self.src, self.dst,
                                self.cnt, layout=self.layout)
                misses = count
                if admitted is not None:
                    admitted[:count] = distinct
                mapped = [owner[e] for e in flat]
            else:
                lease=self.ctl.acquire(distinct,copy,torch.npu.synchronize);self.ctl.validate(lease)
                mapped = [lease[e][0] for e in flat]
            remap=torch.tensor(mapped,dtype=torch.int32,device=x.device).view_as(ids)''');p.write_text(s)
