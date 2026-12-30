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
    store=ExpertStore('/model');path=Path(os.environ.get('W8_TRACE',f'/probe/b0-eager-w8-statefix.vxbUdO/route-c{c}-00-003.pt'));t=torch.load(path,weights_only=True);lid=int(t['layer']);policy=Path(os.environ.get('W8_RANKS','/probe/causal-cold-routes.json'));hot=json.loads(policy.read_text())['rankings'][str(lid)][:128];x=t['x'].npu();ids=t['ids'].int().npu();weights=t['weights'].npu();assert len(x)==c and len(set(hot))==128;unique=sorted(set(t['ids'].flatten().tolist())-set(hot)); assert unique
    table=torch.tensor([hot.index(e) if e in hot else -1 for e in range(256)],dtype=torch.int32,device='npu');host=[store.expert(lid,e) for e in hot];fields=[]
    for pp in [('gate_proj','up_proj'),('down_proj',)]:
        w=np.stack([np.concatenate([g[p][0] for p in pp]).T for g in host]);sc=torch.from_numpy(np.stack([np.concatenate([g[p][1] for p in pp]) for g in host])).bfloat16().npu();fields.extend([torch_npu.npu_format_cast(torch.from_numpy(w).contiguous().npu(),29),sc,None]);del w
    mat=Matvec(Path('/probe/cpusweep.QY22sL/grouped.so'));fn=mat.lib.w8_grouped;fn.argtypes=[C.c_void_p]*4+[C.c_size_t]*3;fn.restype=C.c_int
    packed={}
    for e in unique:
        gg=store.expert(lid,e); pairs=[]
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
    # Compare H1 with same initial hot table and same real routes. Measurement includes
    # runtime discovery and remapping on P. Only genuinely absent rows are transferred.
    import paged_experts_npu as paging
    layer_data=[store.expert(lid,e) for e in unique];banks=[]; field_list=[]
    for key,pp in enumerate([('gate_proj','up_proj'),('down_proj',)]):
        w=np.stack([np.concatenate([g[p][0] for p in pp]).T for g in layer_data]);sc=torch.from_numpy(np.stack([np.concatenate([g[p][1] for p in pp]) for g in layer_data])).bfloat16().npu(); offset=torch.zeros_like(sc,dtype=torch.float32)
        fields[3*key+2]=torch.zeros_like(fields[3*key+1],dtype=torch.float32)
        for f in [torch_npu.npu_format_cast(torch.from_numpy(w).contiguous().npu(),29),sc,offset]:
            width=paging.npu_row_nbytes(f);h=torch.empty((len(unique),width),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(h,f);banks.append(h)
    width=sum(h.shape[1] for h in banks); assert width==3164160
    hot_dict={e:i for i,e in enumerate(hot)};cpu_ids0=ids.cpu();active=set(cpu_ids0.flatten().tolist());victims=[i for i,e in enumerate(hot) if e not in active][:len(unique)];assert len(victims)==len(unique)
    original=[]
    for f in fields:
        h=torch.empty((128,paging.npu_row_nbytes(f)),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(h,f);original.append(h[victims].contiguous().pin_memory());del h
    def restore():
        for j,h in enumerate(original):
            for i,v in enumerate(victims):paging.npu_copy_storage_h2d(fields[j],h[i:i+1],num_rows=1,slot_offset=v,non_blocking=True)
        torch.npu.synchronize()
    def page():
        req=ids.cpu();vals=req.flatten().tolist();in_use=set(vals);miss=sorted(in_use-set(hot));slots=[i for i,e in enumerate(hot) if e not in in_use][:len(miss)];loc=dict(hot_dict)
        for e,v in zip(miss,slots):
            index=unique.index(e);loc[e]=v
            for j,h in enumerate(banks):paging.npu_copy_storage_h2d(fields[j],h[index:index+1],num_rows=1,slot_offset=v,non_blocking=True)
        remap=torch.tensor([loc[e] for e in vals],dtype=torch.int32,device='npu').view_as(ids)
        return native(x,remap,weights,fields)
    def cold_fn():
        evt.synchronize();ret.zero_();q,scale=quant(cpu_x)
        for e in torch.unique(cpu_ids).tolist():
            if e in hot:continue
            ti,rank=torch.where(cpu_ids==e);gate,up=proj(q[ti],scale[ti],packed[e][0]).float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(gate)*up);ret[ti*ids.shape[1]+rank]=proj(aq,asc,packed[e][1]).float()
    pool=ThreadPoolExecutor(1,initializer=lambda:os.sched_setaffinity(0,{8}))
    def hybrid():
        with torch.npu.stream(stream):cpu_x.copy_(x,non_blocking=True);cpu_ids.copy_(ids,non_blocking=True);evt.record(stream)
        task=pool.submit(cold_fn);graph.replay();task.result();device_ret.copy_(ret,non_blocking=True);return (hot_result.float()+(device_ret.view(*ids.shape,-1)*weights.float()[:,:,None]).sum(1)).bfloat16()
    cases={};rng=np.random.default_rng(42);timings={'P_pinned':[],'H1':[]}
    for it in range(110):
        for mode in rng.permutation(list(timings)):
            restore(); begin=time.perf_counter_ns();y=(page if mode=='P_pinned' else hybrid)();torch.npu.synchronize();us=(time.perf_counter_ns()-begin)/1000
            if it>=10:timings[mode].append(us)
            if it in (0,109):
                diff=float((y.cpu().float()-t['output'].float()).abs().max());assert torch.allclose(y.cpu(),t['output'],rtol=.01,atol=.01);cases[mode]=diff
    Path(out).write_text(json.dumps(dict(c=c,trace=str(path),layer=lid,step=t['step'],fixture_sha=__import__('hashlib').sha256(path.read_bytes()).hexdigest(),ranks_sha=__import__('hashlib').sha256(policy.read_bytes()).hexdigest(),unique_cold=unique,expected_misses=len(unique),weight_bytes=width*len(unique),cold_routes=sum(int((t['ids']==e).sum()) for e in unique),hot_slots=128,max_abs=cases,timing={k:dict(p50_us=statistics.median(v),p95_us=float(np.percentile(v,95)),samples_us=v) for k,v in timings.items()},boundary='P: pinned physical page-in and eager native compute; H1: graph hot + CPU + routed return. Common restoration excluded; not same-mode graph benchmark.'),indent=2));pool.shutdown()

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]),sys.argv[2])
