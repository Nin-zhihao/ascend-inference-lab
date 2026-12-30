"""Use mapped host addresses and three small routing vectors for each oversubscribed prefill wave."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();tag="        if self.bulk_prefill and not self.device_pager:";assert s.count(tag)==1;s=s.replace(tag,"        self.gather_prefill = os.environ.get('STRATA_W8_GATHER_WAVE','0') == '1'\n        if self.gather_prefill and (self.bulk_prefill or not self.device_pager):\n            raise ValueError('mapped gather prefill requires mapped banks and no registered-copy override')\n"+tag);before='''                if self.bulk_prefill:
                    from .w8_registered_wave import copy_wave
                    copy_wave(self.banks,self.fields,active,lo,self.k)
                    misses += len(active)''';after='''                if self.bulk_prefill or getattr(self,'gather_prefill',False):
                    if self.bulk_prefill:
                        from .w8_registered_wave import copy_wave
                        copy_wave(self.banks,self.fields,active,lo,self.k)
                    else:
                        # Reuse the decode gather and fixed-address descriptors. active is
                        # already known on the host in this uncaptured prefill path. All
                        # writes, gather, GMM and subsequent descriptor reuse share the
                        # consumer stream. Only count live entries; stale tails are ignored.
                        m=len(active)
                        self.src[:m].copy_(torch.tensor(active,dtype=torch.int32,device='cpu'))
                        self.dst[:m].copy_(torch.tensor([e-lo for e in active],dtype=torch.int32,device='cpu'))
                        self.cnt.fill_(m)
                        compact_page_in(self.hosts,self.slots,self.widths,self.src,self.dst,self.cnt,layout=self.layout)
                    misses += len(active)''';assert s.count(before)==1;p.write_text(s.replace(before,after))
