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
    def cold_fn():
        evt.synchronize();profile = os.environ.get("W8_H_TIMELINE") == "1"
        start=time.time_ns();ret.zero_();q,scale=quant(cpu_x)
        for e in torch.unique(cpu_ids).tolist():
            if e in hot:continue
            ti,rank=torch.where(cpu_ids==e);gate,up=proj(q[ti],scale[ti],packed[e][0]).float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(gate)*up);ret[ti*ids.shape[1]+rank]=proj(aq,asc,packed[e][1]).float()
        if profile: spans.append((start,time.time_ns()))
    spans=[]
    pool=ThreadPoolExecutor(1,initializer=lambda:os.sched_setaffinity(0,{8}));torch.npu.synchronize()
    def step(parallel):
        with torch.npu.stream(stream):cpu_x.copy_(x,non_blocking=True);cpu_ids.copy_(ids,non_blocking=True);evt.record(stream)
        if parallel:
            task=pool.submit(cold_fn);graph.replay();task.result()
        else:
            graph.replay();torch.npu.synchronize();pool.submit(cold_fn).result()
        device_ret.copy_(ret,non_blocking=True);y=(hot_result.float()+(device_ret.view(*ids.shape,-1)*weights.float()[:,:,None]).sum(1)).bfloat16();torch.npu.synchronize();return y
    ref=step(False).cpu(); yy=step(True).cpu();assert torch.equal(ref,yy);diff=(yy.float()-t['output'].float()).abs().max().item();assert torch.allclose(yy,t['output'],rtol=.01,atol=.01)
    times=[[],[]];rng=np.random.default_rng(42)
    for i in range(110):
        for mode in rng.permutation(2):
            begin=time.perf_counter_ns();step(bool(mode));elapsed=(time.perf_counter_ns()-begin)/1000
            if i>=10:times[mode].append(elapsed)
    with open(out,'w') as f:json.dump(dict(c=c,unique_cold=unique,cold_routes=sum(int((t['ids']==e).sum()) for e in unique),d2h_bytes=x.numel()*2+ids.numel()*4,h2d_bytes=ret.numel()*4,max_abs=diff,timing={l:{'p50_us':statistics.median(v),'p95_us':float(np.percentile(v,95)),'samples_us':v} for l,v in zip(['serial','parallel'],times)}),f)
    os.environ["W8_H_TIMELINE"]="1"
    pr=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU]);pr.start()
    with torch.profiler.record_function("hybrid_serial"):step(False)
    with torch.profiler.record_function("hybrid_parallel"):step(True)
    pr.stop();pr.export_chrome_trace(out+".trace.json");Path(out+".cpu.json").write_text(json.dumps(spans));pool.shutdown()

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]),sys.argv[2])
