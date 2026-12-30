"""True checkpoint and decode activations; compare identical cold-route outputs/CPU timing."""
import hashlib,json,random,statistics,sys,time
from pathlib import Path
import torch
from sparse_quant_w8 import run_sparse
pkg=Path('/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe');sys.path.insert(0,str(pkg));from strata_cpu.cpu_executor import CpuInt8Executor
root=Path('/probe');torch.set_num_threads(1);e=CpuInt8Executor('/model');rank=json.loads((root/'causal-cold-routes.json').read_text())['rankings']['0'];hot=set(rank[:128]);rng=random.Random(441);out=[]
try:
    for c in (8,16):
        f=root/f'b0-eager-w8-statefix.vxbUdO/route-c{c}-00-003.pt';t=torch.load(f,weights_only=True);x,ids=t['x'],t['ids'];cold=sorted(set(ids.flatten().tolist())-hot);assert cold
        for label,experts in [('no-cold',[]),('real',cold),('all-cold',sorted(set(ids.flatten().tolist())))]:
            ref=e.run(0,x,ids,experts);new=run_sparse(e,0,x,ids,experts);assert torch.equal(ref,new);times={m:[] for m in ['full-token-quant','sparse-token-quant']};order=list(times)
            if label=='all-cold':assert torch.allclose((new*t['weights'].float()[:,:,None]).sum(1).bfloat16(),t['output'],atol=.01,rtol=.01)
            for i in range(110):
                rng.shuffle(order)
                for name in order:
                    start=time.perf_counter_ns();y=(e.run(0,x,ids,experts) if name=='full-token-quant' else run_sparse(e,0,x,ids,experts));us=(time.perf_counter_ns()-start)/1000
                    if i>=10:times[name].append(us)
                    if i==109:assert torch.equal(y,ref)
            mask=torch.isin(ids,torch.tensor(experts,dtype=ids.dtype));out.append(dict(c=c,case=label,cold_routes=int(mask.sum()),active_tokens=int(mask.any(dim=1).sum()),unique_cold=len(experts),fixture_sha=hashlib.sha256(f.read_bytes()).hexdigest(),max_abs_vs_old=0,medians_us={k:statistics.median(v) for k,v in times.items()},p95_us={k:sorted(v)[94] for k,v in times.items()},samples=times))
    Path(sys.argv[1]).write_text(json.dumps(dict(scope='CPU diagnostic with concurrent G1 correctness job, 4 P workers, warmed shared weights, CPU input through CPU route rows; not idle-machine or service speed.',cpus=e.affinity,cases=out),indent=2))
finally:e.pool.shutdown()
