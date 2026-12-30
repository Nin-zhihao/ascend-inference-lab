"""Compare packaged eager service page-in on identical, restored real W8 slots."""
import argparse,copy,json,random,statistics,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch,torch_npu
from sglang.srt.hardware_backend.npu.moe.w8_stage_ring import get_ring
from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import W8PagedLayer,FIELDS,staging
from sglang.kernels.ops.moe.eager_slots_w8 import EagerSlots
from sglang.kernels.ops.moe import paged_experts_npu as paging

def run(root,plan,out):
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True;ring=get_ring();assert ring.storage.numel()==6328320
    specs=[json.loads(i) for i in Path('/probe/b0-eager-w8-statefix.vxbUdO/experts-228.jsonl').read_text().splitlines()];ranks=json.loads((plan/'ranks.json').read_text())['rankings'];jobs=json.loads((plan/'schedule.json').read_text())['measure'];rng=random.Random(9217)
    with out.open('x') as stream:
        for lid in (0,10,20,30,39):
            record,=[x for x in specs if x['layer']==lid];obj=W8PagedLayer.__new__(W8PagedLayer);obj.e=256;obj.k=128;obj.bytes=3164160;obj.fields=[];obj.host=[];obj.ctl=EagerSlots(128);obj.layer=lid;obj.device_pager=obj.keep_prefill=False;obj.calls=0
            for name in FIELDS:
                d=record['fields'][name];w=d['storage_bytes'];dt=getattr(torch,d['dtype'].split('.')[-1]);shape=(128,*d['shape'][1:]);f=paging.npu_alloc_opaque_slot_table(shape,dt,torch.device('npu:0'),29) if d['format']==29 else torch.empty(shape,dtype=dt,device='npu');obj.fields.append(f);obj.host.append(torch.from_file(f'/store/{lid}-{name}.nzrow',size=w,dtype=torch.uint8).reshape(256,-1))
            hot=ranks[str(lid)][:128];assert len(set(hot))==128
            def write(j,e,v):
                row=obj.host[j][e];b=staging()[:row.numel()];b.copy_(row);paging.npu_copy_storage_h2d(obj.fields[j],b.view(1,-1),slot_offset=v,num_rows=1)
            lease=obj.ctl.acquire(hot,write,torch.npu.synchronize);obj.ctl.validate(lease);assert obj.ctl.owners==hot;initial=copy.deepcopy(obj.ctl)
            for c in (8,16):
                job=next(j for j in jobs if j['layer']==lid and j['split']=='heldout' and j['rows']==c);f=root/job['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==job['fixture_sha'];t=torch.load(f,weights_only=True);x=t['x'].npu();tk=SimpleNamespace(topk_ids=t['ids'].npu(),topk_weights=t['weights'].npu());misses=len(set(t['ids'].flatten().tolist())-set(hot));assert misses==job['unique_cold'] and misses>0;sample={'sync':[],'ring':[]};order=list(sample);worst=0.;stage_checks=0
                for it in range(110):
                    rng.shuffle(order)
                    for mode in order:
                        dirty=[(e,i) for i,e in enumerate(hot) if obj.ctl.owners[i]!=e]
                        for e,i in dirty:
                            for j in range(6):write(j,e,i)
                        torch.npu.synchronize();obj.ctl=copy.deepcopy(initial);assert obj.ctl.owners==hot;obj.ring=ring if mode=='ring' else None;old=ring.submits;torch.npu.synchronize();start=time.perf_counter_ns();y=obj(x,tk);torch.npu.synchronize();us=(time.perf_counter_ns()-start)/1000;assert ring.submits-old==(6*misses if mode=='ring' else 0)
                        if it>=10:sample[mode].append(us)
                        if it in (0,109):
                            got=y.cpu();assert torch.allclose(got,t['output'],atol=.01,rtol=.01);worst=max(worst,(got.float()-t['output'].float()).abs().max().item());idx=[(v,e) for v,e in enumerate(obj.ctl.owners) if e not in hot];assert len(idx)==misses
                            for field,h in zip(obj.fields,obj.host):
                                buf=torch.empty((128,paging.npu_row_nbytes(field)),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(buf,field)
                                for v,e in idx:assert torch.equal(h[e],buf[v]);stage_checks+=h.shape[1]
                                del buf
                stats={m:dict(p50_us=statistics.median(v),p95_us=float(np.percentile(v,95)),samples=v) for m,v in sample.items()};stream.write(json.dumps(dict(**job,staging_bytes=ring.storage.numel(),actual_payload=misses*obj.bytes,physical_bytes_checked=stage_checks,max_abs=worst,speedup=stats['sync']['p50_us']/stats['ring']['p50_us'],modes=stats))+'\n');stream.flush()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fixtures',type=Path);p.add_argument('plan',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.fixtures,a.plan,a.out)
