"""Measure installed eager P/H service functions with a frozen entry placement.

Each ordered pair has a preceding real P/H call. Restore any overwritten physical
slots AND the LRU ages/leases outside timing, so the four target calls enter with
identical residency. This isolates branch history; natural miss churn is separate.
"""
import argparse, copy, hashlib, json, os, random, statistics, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import torch, torch_npu
from sglang.kernels.ops.moe import paged_experts_npu as paging
from sglang.kernels.ops.moe.eager_slots_w8 import EagerSlots
from sglang.srt.hardware_backend.npu.moe.w8_hybrid_layer import W8HybridLayer
from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import FIELDS,staging
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor

ROOT=Path('/probe'); REF=ROOT/'b0-eager-w8-statefix.vxbUdO/experts-228.jsonl'
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def layer_for(lid, ranks, cpu, dispatch):
    obj=W8HybridLayer.__new__(W8HybridLayer);obj.layer=lid;obj.e=256;obj.k=128;obj.bytes=3164160;obj.fields=[];obj.host=[];obj.ctl=EagerSlots(obj.k);obj.steps=obj.calls=0
    obj.cpu=cpu;obj.dispatch=dispatch;obj.return_mode='H1';obj.previous='P';obj.initialized_hot=True;obj.selector=None
    row,=[r for line in REF.read_text().splitlines() if (r:=json.loads(line))['layer']==lid];assert row['scheme']=='ModelSlimW8A8Int8MoE'
    for name in FIELDS:
        f=row['fields'][name];path=Path('/frozen-store')/f'{lid}-{name}.nzrow';size=f['storage_bytes'];assert path.stat().st_size==size and f['shape'][0]==256
        obj.host.append(torch.from_file(str(path),shared=False,size=size,dtype=torch.uint8).reshape(256,-1))
        shape=(128,*f['shape'][1:]);dtype=getattr(torch,f['dtype'].split('.')[-1]);device=torch.device('npu:0');t=paging.npu_alloc_opaque_slot_table(shape,dtype,device,29) if f['format']==29 else torch.empty(shape,device=device,dtype=dtype)
        assert paging.npu_row_nbytes(t)*256==size and torch_npu.get_npu_format(t)==f['format'];obj.fields.append(t)
    def write(j,e,v):
        row=obj.host[j][e];b=staging()[:row.numel()];b.copy_(row);paging.npu_copy_storage_h2d(obj.fields[j],b.view(1,-1),num_rows=1,slot_offset=v)
    owners=ranks[:128];assert sorted(ranks)==list(range(256));obj.ctl.install_at({e:i for i,e in enumerate(owners)},write,torch.npu.synchronize);initial=copy.deepcopy(obj.ctl)
    def restore():
        dirty={e:i for i,e in enumerate(owners) if obj.ctl.owners[i]!=e}
        obj.ctl.install_at(dirty,write,torch.npu.synchronize);assert obj.ctl.owners==owners;obj.ctl=copy.deepcopy(initial)
    return obj,restore

def measure(obj,restore,t,job):
    ids=t['ids'];x=t['x'].npu();tk=SimpleNamespace(topk_weights=t['weights'].npu(),topk_ids=ids.npu());hot=set(obj.ctl.owners);cold=set(ids.flatten().tolist())-hot;assert len(cold)==job['unique_cold'] and sum(e not in hot for e in ids.flatten().tolist())==job['cold_routes'];target=t['output'];rng=random.Random(9217);samples={s:[] for s in ('PP','PH','HP','HH')};errors={}
    for it in range(110):
        order=list(samples);rng.shuffle(order)
        for pair in order:
            restore();obj.policy=pair[0];prev=obj(x,tk);torch.npu.synchronize();restore();obj.policy=pair[1];start=time.perf_counter_ns();y=obj(x,tk);torch.npu.synchronize();us=(time.perf_counter_ns()-start)/1000
            if it>=10:samples[pair].append(us)
            if it in (0,109):
                for value in (prev,y):
                    out=value.cpu();assert torch.isfinite(out).all() and torch.allclose(out,target,atol=.01,rtol=.01),(job,pair)
                errors[pair]=float((y.cpu().float()-target.float()).abs().max())
    restore();median={s:statistics.median(v) for s,v in samples.items()};return dict(**job,samples_us=samples,p50_us=median,p95_us={s:sorted(v)[94] for s,v in samples.items()},switch_surcharge_us={'to_P':max(0.,median['HP']-median['PP']),'to_H':max(0.,median['PH']-median['HH'])},max_abs=errors,observed_workers=obj.cpu.workers,cpus=obj.cpu.affinity,packed_peak_bytes=obj.cpu.peak,comparison='fixed entry residency; warm repeated fixture; real eager sync mmap service paths; does not include selector lookup or model-wide cache churn')

def main():
    p=argparse.ArgumentParser();p.add_argument('fixtures',type=Path);p.add_argument('plan',type=Path);p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    ranks=json.loads((a.plan/'ranks.json').read_text())['rankings'];jobs=json.loads((a.plan/'schedule.json').read_text())['measure'];assert jobs and {j['split'] for j in jobs}=={'tune','heldout'}
    cpu=CpuInt8Executor('/model');dispatch=ThreadPoolExecutor(1);a.out.mkdir(exist_ok=False)
    try:
        for lid in sorted({j['layer'] for j in jobs}):
            obj,restore=layer_for(lid,ranks[str(lid)],cpu,dispatch)
            for j in [j for j in jobs if j['layer']==lid]:
                f=a.fixtures/j['file'];assert sha(f)==j['fixture_sha'];t=torch.load(f,weights_only=True);assert (t['step'],t['layer'],len(t['x']))==(j['step'],lid,j['rows']);r=measure(obj,restore,t,j);r.update(placement_sha=sha(a.plan/'ranks.json'),inventory_sha=sha(REF),source_sha=os.environ['STRATA_H_SOURCE'],image_sha=os.environ['STRATA_H_IMAGE']);(a.out/(f.stem+'.json')).write_text(json.dumps(r))
            del obj,restore;torch.npu.empty_cache()
    finally:dispatch.shutdown();cpu.pool.shutdown()
if __name__=='__main__':main()
