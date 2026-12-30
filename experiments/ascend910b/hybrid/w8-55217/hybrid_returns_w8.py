"""Frozen single-layer heterogeneous replay; host/return traffic and hot GMM included."""
import ctypes as C,json,os,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch,torch_npu
from w8_store import ExpertStore
from w8_dot_test import Matvec
from paged_native_w8 import native
from staged_w8 import quant


def run(c,out):
    torch.set_num_threads(1);torch.npu.config.allow_internal_format=True;torch.npu.set_device(0)
    store=ExpertStore('/model');t=torch.load(f'/probe/b0-eager-w8-statefix.vxbUdO/route-c{c}-00-003.pt',weights_only=True);x=t['x'].npu();ids=t['ids'].int().npu();weights=t['weights'].npu();hot=json.loads(Path('/probe/causal-cold-routes.json').read_text())['rankings']['0'][:128];unique=sorted(set(t['ids'].flatten().tolist())-set(hot)); assert unique
    table=torch.tensor([hot.index(e) if e in hot else -1 for e in range(256)],dtype=torch.int32,device='npu');host=[store.expert(0,e) for e in hot];fields=[]
    for pp in [('gate_proj','up_proj'),('down_proj',)]:
        w=np.stack([np.concatenate([g[p][0] for p in pp]).T for g in host]);sc=torch.from_numpy(np.stack([np.concatenate([g[p][1] for p in pp]) for g in host])).bfloat16().npu();fields.extend([torch_npu.npu_format_cast(torch.from_numpy(w).contiguous().npu(),29),sc,None]);del w
    mat=Matvec(Path('/probe/cpusweep.QY22sL/grouped.so'));fn=mat.lib.w8_grouped;fn.argtypes=[C.c_void_p]*4+[C.c_size_t]*3;fn.restype=C.c_int
    packed={}
    for e in unique:
        gg=store.expert(0,e); pairs=[]
        for pp in [('gate_proj','up_proj'),('down_proj',)]:
            w=np.concatenate([gg[p][0] for p in pp]);s=torch.from_numpy(np.concatenate([gg[p][1] for p in pp])).bfloat16();pairs.append((w,w.sum(1,dtype=np.int32),s))
        packed[e]=pairs
    def proj(q,scale,pair):
        w,sums,ws=pair;q=q.contiguous().numpy();o=np.empty((len(q),len(w)),np.int32);assert fn(q.ctypes.data,w.ctypes.data,sums.ctypes.data,o.ctypes.data,w.shape[1],len(w),len(q))==0
        return (torch.from_numpy(o).float()*scale[:,None]*ws).bfloat16()
    cpu_x=torch.empty_like(t['x'],pin_memory=True);cpu_ids=torch.empty_like(t['ids'].int(),pin_memory=True);ret=torch.empty((ids.numel(),x.shape[1]),dtype=torch.float32,pin_memory=True);device_ret=torch.empty_like(ret,device='npu');stream=torch.npu.Stream();evt=torch.npu.Event();hot_result=None
    def hot_fn():
        mapped=table[ids.long()];return native(x,mapped.clamp_min(0),weights.masked_fill(mapped<0,0),fields)
    hot_fn();torch.npu.synchronize();graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):hot_result=hot_fn()
    # The addresses are fixed; the packed length always comes from the current step.
    route_pos=torch.empty(ids.numel(),dtype=torch.int32,pin_memory=True); pos_dev=torch.empty_like(route_pos,device='npu');cpu_w=torch.empty_like(t['weights'].float(),pin_memory=True)
    aggregate=torch.empty((len(x),x.shape[1]),dtype=torch.float32,pin_memory=True);agg_dev=torch.empty_like(aggregate,device='npu');tmp=torch.empty_like(aggregate,device='npu')
    pool=ThreadPoolExecutor(1,initializer=lambda:os.sched_setaffinity(0,{8}))
    def cold(mode):
        evt.synchronize();q,scale=quant(cpu_x); used=0
        if mode=='H3':aggregate.zero_()
        if mode=='H1':ret.zero_()
        for e in torch.unique(cpu_ids).tolist():
            if e in hot:continue
            ti,rank=torch.where(cpu_ids==e);gate,up=proj(q[ti],scale[ti],packed[e][0]).float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(gate)*up);v=proj(aq,asc,packed[e][1]).float();pos=ti*ids.shape[1]+rank;n=len(ti)
            if mode=='H1':ret[pos]=v
            elif mode=='H2':ret[used:used+n].copy_(v);route_pos[used:used+n].copy_(pos.int())
            else:aggregate.index_add_(0,ti,v*cpu_w[ti,rank,None])
            used+=n
        return used
    def step(mode):
        with torch.npu.stream(stream):
            cpu_x.copy_(x,non_blocking=True);cpu_ids.copy_(ids,non_blocking=True)
            if mode=='H3':cpu_w.copy_(weights,non_blocking=True)
            evt.record(stream)
        task=pool.submit(cold,mode);graph.replay();n=task.result()
        if mode=='H1':
            device_ret.copy_(ret,non_blocking=True);correction=(device_ret.view(*ids.shape,-1)*weights.float()[:,:,None]).sum(1); up=ret.numel()*4
        elif mode=='H2':
            device_ret[:n].copy_(ret[:n],non_blocking=True);pos_dev[:n].copy_(route_pos[:n],non_blocking=True);pos=pos_dev[:n].long();tmp.zero_();tmp.index_add_(0,pos//ids.shape[1],device_ret[:n]*weights.flatten()[pos,None].float());correction=tmp;up=n*(x.shape[1]*4+4)
        else:agg_dev.copy_(aggregate,non_blocking=True);correction=agg_dev;up=aggregate.numel()*4
        y=(hot_result.float()+correction).bfloat16();torch.npu.synchronize();return y,n,up
    cases={};ref=step('H1')[0].cpu();rng=np.random.default_rng(42)
    for mode in ('H1','H2','H3'):
        y,n,up=step(mode);y=y.cpu();assert torch.allclose(y,t['output'],rtol=.01,atol=.01);assert torch.allclose(y,ref,rtol=.01,atol=.01)
        cases[mode]=dict(cold_routes=n,h2d_bytes=up,d2h_bytes=x.numel()*2+ids.numel()*4+(cpu_w.numel()*4 if mode=='H3' else 0),max_abs_vs_hot_cold_ref=(y.float()-ref.float()).abs().max().item(),max_abs_vs_b0=(y.float()-t['output'].float()).abs().max().item(),samples_us=[])
    for i in range(110):
        for mode in rng.permutation(list(cases)):
            begin=time.perf_counter_ns();step(mode);elapsed=(time.perf_counter_ns()-begin)/1000
            if i>=10:cases[mode]['samples_us'].append(elapsed)
    for v in cases.values():v.update(p50_us=statistics.median(v['samples_us']),p95_us=float(np.percentile(v['samples_us'],95)))
    Path(out).write_text(json.dumps(dict(c=c,unique_cold=unique,cases=cases),indent=2));pool.shutdown()

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]),sys.argv[2])
