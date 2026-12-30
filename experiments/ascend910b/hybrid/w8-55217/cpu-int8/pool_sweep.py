"""CPU thread-pool and grouped projections on frozen routes, same W8 semantics."""
import argparse,ctypes as C,json,os,time,threading,queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from w8_store import ExpertStore
from staged_w8 import quant
from w8_dot_test import Matvec

p=argparse.ArgumentParser();p.add_argument('library',type=Path);p.add_argument('checkpoint');p.add_argument('trace',type=Path);p.add_argument('output',type=Path);a=p.parse_args();torch.set_num_threads(1)
t=torch.load(a.trace,weights_only=True);x,ids,prob=(t[k] for k in ('x','ids','weights'));q,xs=quant(x);store=ExpertStore(a.checkpoint);mat=Matvec(a.library)
fn=mat.lib.w8_grouped;fn.argtypes=[C.c_void_p]*4+[C.c_size_t]*3;fn.restype=C.c_int

def pack(w,s):return (w,w.sum(1,dtype=np.int32),torch.from_numpy(s.copy()).bfloat16())
weights={}; jobs=[]
for e in torch.unique(ids).tolist():
    w=store.expert(0,e); weights[e]=(pack(np.concatenate([w['gate_proj'][0],w['up_proj'][0]]),np.concatenate([w['gate_proj'][1],w['up_proj'][1]])),pack(*w['down_proj']));idx,rank=torch.where(ids==e);jobs.append((e,idx,rank))

def project(q,scale,pair,group):
    inp=q.contiguous().numpy();w,sums,ws=pair;out=np.empty((len(inp),len(w)),dtype=np.int32)
    if group:
        rc=fn(inp.ctypes.data,w.ctypes.data,sums.ctypes.data,out.ctypes.data,w.shape[1],len(w),len(inp));assert rc==0
    else:
        for i,row in enumerate(inp):mat.run(row,w,sums,out[i],2)
    return (torch.from_numpy(out).float()*scale[:,None]*ws).bfloat16()

def execute(job,group):
    e,idx,rank=job
    gate,up=project(q[idx],xs[idx],weights[e][0],group).float().chunk(2,-1)
    aq,asc=quant(torch.nn.functional.silu(gate)*up)
    return idx,rank,project(aq,asc,weights[e][1],group)

def combine(result):
    routes=torch.empty((*ids.shape,x.shape[-1]),dtype=x.dtype)
    for idx,rank,y in result:routes[idx,rank]=y
    return (routes.float()*prob.float()[:,:,None]).sum(1).bfloat16()

allowed=os.sched_getaffinity(0); freq={i:int(Path(f'/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq').read_text()) for i in allowed}; siblings=lambda i:Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip(); pc=[min(i for i in allowed if siblings(i)==s) for s in sorted({siblings(i) for i in allowed if freq[i]>min(freq.values())})]; pc=sorted(pc)[1:]; ec=sorted(i for i in allowed if freq[i]==min(freq.values()))
ref=combine(execute(job,False) for job in jobs);assert torch.allclose(ref,t['output'],rtol=.01,atol=.01)
for n in (1,2,4,6,8,12,16,24):
    for policy,aff in [('default',[]),('pcores',pc),('p_and_e',pc+ec)]:
        if aff and len(aff)<n:continue
        coreq=queue.Queue();[coreq.put(i) for i in aff[:n]]
        def init():
            if aff:os.sched_setaffinity(0,{coreq.get_nowait()})
        with ThreadPoolExecutor(n,initializer=init) as pool:
            for grouped in (False,True):
                def run():return combine(pool.map(lambda j:execute(j,grouped),jobs))
                assert torch.equal(ref,run()); times=[]
                for i in range(110):
                    st=time.perf_counter_ns();run();dt=(time.perf_counter_ns()-st)/1000
                    if i>=10:times.append(dt)
                with a.output.open('a') as f:f.write(json.dumps(dict(workers=n,policy=policy,cpus=aff[:n],grouped=grouped,requested_rows=len(x),jobs=len(jobs),correct=True,p50_us=float(np.median(times)),p95_us=float(np.percentile(times,95)),samples_us=times))+'\n')
