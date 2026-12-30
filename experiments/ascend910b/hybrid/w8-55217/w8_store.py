"""Read-only, bounded host view over original ModelSlim weights (no full weight copy)."""
from pathlib import Path
import json, mmap, struct

import numpy as np

class ExpertStore:
    def __init__(self, path):
        self.root=Path(path).resolve(strict=True)
        self.index=json.loads((self.root/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
        self.views={}
        self.config=json.loads((self.root/'config.json').read_text())['text_config']

    def tensor(self,key,expected,dtype):
        path=(self.root/self.index[key]).resolve(strict=True)
        if path.parent!=self.root: raise ValueError('shard outside checkpoint')
        if path not in self.views:
            with path.open('rb') as f:
                view=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
                length,=struct.unpack_from('<Q',view)
                if length>100_000_000 or 8+length>len(view): raise ValueError('invalid header')
                self.views[path]=(view,json.loads(view[8:8+length]),length+8)
        view,h,base=self.views[path]; m=h[key]; start,end=m['data_offsets']; dt=np.dtype(dtype)
        if m['shape']!=list(expected) or m['dtype']!=({'int8':'I8','float32':'F32'}[dt.name]) or not 0<=start<=end<=len(view)-base or end-start!=int(np.prod(expected))*dt.itemsize: raise ValueError(key)
        return np.frombuffer(view,dtype=dt,count=int(np.prod(expected)),offset=base+start).reshape(expected)

    def expert(self,layer,e):
        pre=f'model.language_model.layers.{layer}.mlp.experts.{e}.'; ans={}
        h=int(self.config['hidden_size']); m=int(self.config['moe_intermediate_size'])
        for proj in ['gate_proj','up_proj','down_proj']:
            n,k=(h,m) if proj=='down_proj' else (m,h); key=pre+proj+'.'
            w=self.tensor(key+'weight',(n,k),'i1');sc=self.tensor(key+'weight_scale',(n,1),'<f4').ravel()
            if self.tensor(key+'weight_offset',(n,1),'<f4').any():raise ValueError('unsupported nonzero offset: '+key)
            ans[proj]=(w,sc)
        return ans

    def close(self):
        # Only after callers release arrays; BufferError must not be suppressed.
        for view,_,_ in self.views.values(): view.close()
        self.views.clear()
