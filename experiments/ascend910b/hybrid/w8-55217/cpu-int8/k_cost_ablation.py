"""CPU-only K4/K5/K6 ablation: same routed W8 weights, single-/multi-row jobs and memory."""
import argparse,ctypes as C,gc,json,random,resource,statistics,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
pkg=Path('/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe');sys.path.insert(0,str(pkg));from strata_cpu.cpu_executor import CpuInt8Executor,quant
from strata_cpu.w8_store import ExpertStore
p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();torch.set_num_threads(1);store=ExpertStore('/model'); cpu=CpuInt8Executor('/model');t=torch.load('/probe/b0-eager-w8-statefix.vxbUdO/route-c8-00-003.pt',weights_only=True);x,ids,prob=(t[k] for k in ('x','ids','weights')); e=ids[0,0].item();weights=store.expert(0,e);where=torch.where(ids==e)[0];x=x[where];raw={k:(torch.from_numpy(w.astype(np.float32))*torch.from_numpy(s.copy()).bfloat16().float()[:,None]).contiguous() for k,(w,s) in weights.items()};pack=cpu.get(0,e)
def simd(prepared,group):
    if not prepared:
        cpu.packs.clear();cpu.bytes=0
    gu,down=cpu.get(0,e);q,sc=quant(x)
    def proj(q,sc,w):return cpu.project(q,sc,w) if group else torch.cat([cpu.project(q[i:i+1],sc[i:i+1],w) for i in range(len(q))])
    g,u=proj(q,sc,gu).float().chunk(2,-1);q,sc=quant(torch.nn.functional.silu(g)*u);return proj(q,sc,down)
def fp():
    xx=x.float();gate=xx@raw['gate_proj'].T;up=xx@raw['up_proj'].T;return ((torch.nn.functional.silu(gate)*up)@raw['down_proj'].T).bfloat16()
ref=simd(True,True);assert torch.equal(ref,simd(False,False));floating=fp();baseline_error=float((ref.float()-floating.float()).norm()/floating.float().norm());modes={'f32_dequantized':fp,'int8_pack_each':lambda:simd(False,False),'int8_cached':lambda:simd(True,False),'int8_grouped':lambda:simd(True,True)};sam={m:[] for m in modes};order=list(modes);rng=random.Random(42)
for i in range(110):
    rng.shuffle(order)
    for key in order:
        st=time.perf_counter_ns();modes[key]();dt=(time.perf_counter_ns()-st)/1000
        if i>=10:sam[key].append(dt)
# Isolate actual expert workload pool lifetime (same worker number; warm persistent cache both ways).
cold=ids.unique().tolist();full_x=t['x']; gold=cpu.run(0,full_x,ids,cold);old=cpu.pool
# Temporary workers need the same affinity scheme as the persistent instance.
import os,threading
for k in ('persistent','recreate'):
    sam[k]=[]
    for i in range(110):
        st=time.perf_counter_ns()
        if k=='recreate':
            it=iter(cpu.affinity);lock=threading.Lock()
            def init():
                with lock:core=next(it)
                os.sched_setaffinity(0,{core});torch.set_num_threads(1)
            cpu.pool=ThreadPoolExecutor(cpu.workers,initializer=init)
        yy=cpu.run(0,full_x,ids,cold)
        if k=='recreate':cpu.pool.shutdown();cpu.pool=old
        dt=(time.perf_counter_ns()-st)/1000;assert torch.equal(yy,gold)
        if i>=10:sam[k].append(dt)
result=dict(single_expert=e,routed_tokens=len(where),cpu_affinity=cpu.affinity,cached_pack_peak_bytes=cpu.peak,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,fp32_reference_rel_l2=baseline_error,notes='f32 uses dequantized original INT8 and BF16-rounded per-channel scales, floating activations; no activation quantization. One CPU thread for projection modes, 4 workers for pool lifetime.',timings={k:dict(p50_us=statistics.median(v),p95_us=float(np.percentile(v,95)),samples_us=v) for k,v in sam.items()});Path(a.out).write_text(json.dumps(result,indent=2));cpu.pool.shutdown()
