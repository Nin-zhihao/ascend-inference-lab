"""Enable bounded token waves on the original graph gather pager, leaving prefill unchanged outside short inputs."""
from pathlib import Path
import sys
p=Path(sys.argv[1]);text=p.read_text();key="        self.device_pager=os.environ.get('STRATA_W8_DEVICE_PAGER','0')=='1'";assert text.count(key)==1
text=text.replace(key,key+'''
        self.decode_waves = os.environ.get('STRATA_W8_DECODE_WAVES','0')=='1'
        if self.decode_waves and not self.device_pager:
            raise ValueError('short token waves require device paging')''')
a=text.index('    def __call__(self,x,topk):');b=text.index('        if self.device_pager:\n',a)
old=text[a:b];assert 'return native(x,rid,rw,self.fields)' in old and old.count('fast_decide')==1
body=old[old.index('            T='):];body='\n'.join(line[4:] for line in body.splitlines())
new='''    def _device_wave(self,x,ids,weights):
'''+body+'''

    def __call__(self,x,topk):
        ids=topk.topk_ids.int();weights=topk.topk_weights
        if self.device_pager and 0<ids.numel()<=self.k:
            return self._device_wave(x,ids,weights)
        if getattr(self,'decode_waves',False) and 0<len(x)<=16 and ids.shape[1]<=self.k:
            # All ranks for one token stay together. Each fixed wave performs
            # native ordered finalize before the same stream can reuse its slots.
            limit=self.k//ids.shape[1]
            outputs=[]
            for start in range(0,len(x),limit):
                end=min(start+limit,len(x))
                outputs.append(self._device_wave(x[start:end],ids[start:end],weights[start:end]))
            return torch.cat(outputs,dim=0)
''';p.write_text(text[:a]+new+text[b:])
