"""One hot-cache expert, one real decode activation, one pinned worker; no device transfers."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from w8_dot_test import Matvec, load_expert
from staged_w8 import quant

p=argparse.ArgumentParser();p.add_argument('library',type=Path);p.add_argument('checkpoint',type=Path);p.add_argument('trace',type=Path);a=p.parse_args()
torch.set_num_threads(1)
dot=Matvec(a.library); trace=torch.load(a.trace,weights_only=True);x=trace['x'][:1];eid=int(trace['ids'][0,0]);w=load_expert(a.checkpoint,0,eid)
def packed(projs):
    weights=np.concatenate([w[k][0] for k in projs]); scale=torch.from_numpy(np.concatenate([w[k][1] for k in projs])).bfloat16(); return weights,weights.sum(1,dtype=np.int32),scale,np.empty(len(weights),dtype=np.int32)
gu=packed(('gate_proj','up_proj'));down=packed(('down_proj',))
def project(q,scale,pair,mode):
    w,sums,ws,out=pair;dot.run(q.numpy(),w,sums,out,mode);return (torch.from_numpy(out).float()*scale[:,None]*ws).bfloat16()
def run(mode):
    q,scale=quant(x);gate,up=project(q,scale,gu,mode).float().chunk(2,-1);q,scale=quant(torch.nn.functional.silu(gate)*up);return project(q,scale,down,mode)
ref=run(0);assert torch.equal(ref,run(1)) and torch.equal(ref,run(2));rng=np.random.default_rng(42); samples=[[],[],[]]
for i in range(110):
    for m in rng.permutation(3):
        start=time.perf_counter_ns();run(int(m));elapsed=(time.perf_counter_ns()-start)/1000
        if i>=10:samples[m].append(elapsed)
print(json.dumps(dict(expert=eid,trace=a.trace.name,isa=dot.mask,samples=100,result_exact=True,latency_us={k:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95))) for k,v in zip(('scalar','avx2','vnni'),samples)}),indent=2))
