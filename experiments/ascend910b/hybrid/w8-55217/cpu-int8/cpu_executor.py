"""CPU execution of original ModelSlim W8 rows. Shared, bounded CPU pack cache."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import os, threading
from pathlib import Path
import numpy as np
import torch
from .w8_store import ExpertStore


def quant(x):
    fp=x.float(); scale=fp.abs().amax(-1)/127
    return (fp/torch.where(scale==0,1.,scale)[:,None]).round().clamp(-128,127).to(torch.int8),scale

class CpuInt8Executor:
    def __init__(self, path, budget=64<<20, workers=4):
        self.store=ExpertStore(path);self.packs=OrderedDict();self.bytes=0;self.peak=0;self.budget=budget
        self.lib=C.CDLL(str(Path(__file__).with_name('w8_kernel.so'))); self.lib.w8_isa_mask.restype=C.c_int
        if self.lib.w8_isa_mask()&4==0:raise RuntimeError('This K candidate requires AVX-VNNI')
        self.fn=self.lib.w8_grouped;self.fn.argtypes=[C.c_void_p]*4+[C.c_size_t]*3;self.fn.restype=C.c_int
        allowed=os.sched_getaffinity(0);freq={i:int(Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq').read_text()) for i in allowed}
        pcores={Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip():i for i in sorted(allowed,reverse=True) if freq[i]>min(freq.values())}; selected=sorted(pcores.values())[1:1+workers]
        if len(selected)!=workers:raise RuntimeError(f'not enough P cores: {selected}')
        self.affinity=selected; it=iter(selected);lock=threading.Lock()
        def init():
            with lock:core=next(it)
            os.sched_setaffinity(0,{core});torch.set_num_threads(1)
        self.pool=ThreadPoolExecutor(workers,initializer=init);self.workers=workers
    def get(self,layer,e):
        key=(layer,e)
        if key in self.packs:self.packs.move_to_end(key);return self.packs[key][0]
        original=self.store.expert(layer,e); pairs=[];owned=0
        for names in [('gate_proj','up_proj'),('down_proj',)]:
            w=np.concatenate([original[n][0] for n in names]) if len(names)>1 else original[names[0]][0]
            s=torch.from_numpy(np.concatenate([original[n][1] for n in names])).bfloat16();sums=w.sum(1,dtype=np.int32);pairs.append((w,sums,s));owned+=(w.nbytes if len(names)>1 else 0)+sums.nbytes+s.numel()*2
        if owned>self.budget:raise MemoryError('single pack exceeds cache limit')
        while self.bytes+owned>self.budget:
            _,(_,size)=self.packs.popitem(last=False);self.bytes-=size
        self.packs[key]=pairs,owned;self.bytes+=owned;self.peak=max(self.peak,self.bytes);return pairs
    def project(self,q,scale,pair):
        w,sums,ws=pair;inp=q.contiguous().numpy();o=np.empty((len(inp),len(w)),dtype=np.int32)
        if self.fn(inp.ctypes.data,w.ctypes.data,sums.ctypes.data,o.ctypes.data,w.shape[1],len(w),len(inp)):raise RuntimeError('VNNI dispatch rejected projection')
        return (torch.from_numpy(o).float()*scale[:,None]*ws).bfloat16()
    def run(self,layer,x,ids,cold):
        q,sc=quant(x); routes=torch.zeros((*ids.shape,x.shape[-1]),dtype=torch.float32); jobs=[]
        def task(loc,pack):
            row,rank=loc;g,u=self.project(q[row],sc[row],pack[0]).float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(g)*u);return row,rank,self.project(aq,asc,pack[1])
        # At most workers live packs outside cache; drain before admitting more.
        for start in range(0,len(cold),self.workers):
            jobs=[self.pool.submit(task,torch.where(ids==e),self.get(layer,e)) for e in cold[start:start+self.workers]]
            for f in jobs:
                rows,ranks,value=f.result();routes[rows,ranks]=value.float()
        return routes
