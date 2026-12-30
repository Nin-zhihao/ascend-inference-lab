"""Check short graph waves and their physical slots against native W8 on a real C16 sequence."""
import copy
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu
from handoff_device_probe import layer,native,paging
from sglang.kernels.ops.moe.eager_slots_w8 import EagerSlots


def pager(template,k):
    o=copy.copy(template);o.k=k;o.decode_waves=True;o.ctl=EagerSlots(k);o.keep_prefill=o.gather_prefill=True;o.bulk_prefill=False;o.ring=None;o.fields=[]
    dev=template.fields[0].device
    for f in template.fields:
        shape=(k,*f.shape[1:]);fmt=torch_npu.get_npu_format(f)
        ff=paging.npu_alloc_opaque_slot_table(shape,f.dtype,dev,fmt) if fmt==29 else torch.empty(shape,dtype=f.dtype,device=dev)
        assert paging.npu_row_nbytes(ff)==paging.npu_row_nbytes(f);o.fields.append(ff)
    o.src=torch.zeros(k,dtype=torch.int32,device=dev);o.dst=torch.empty_like(o.src);o.se=torch.full_like(o.src,-1);o.es=torch.full((256,),-1,dtype=torch.int32,device=dev);o.ages=torch.zeros_like(o.src);o.step=torch.zeros(1,dtype=torch.int32,device=dev);o.cnt=torch.zeros_like(o.step)
    o.slots=torch.tensor([f.untyped_storage().data_ptr() for f in o.fields],device=dev,dtype=torch.int64);return o


def reset(o):
    o.se.fill_(-1);o.es.fill_(-1);o.ages.zero_();o.step.zero_();o.cnt.zero_()


def check(o):
    owners=o.se.cpu().tolist();rev=o.es.cpu().tolist();used=[i for i,e in enumerate(owners) if e>=0];assert all(rev[owners[i]]==i for i in used) and all(v<0 or owners[v]==e for e,v in enumerate(rev))
    for f,bank in zip(o.fields,o.host):
        out=torch.empty((o.k,paging.npu_row_nbytes(f)),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(out,f);assert torch.equal(out[used],bank[[owners[i] for i in used]])
    return len(used)


def main():
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    root=Path('/probe');plan=root/'costs.rPn7yt/plan/schedule.json';assert hashlib.sha256(plan.read_bytes()).hexdigest()=='fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da';jobs=[r for r in json.loads(plan.read_bytes())['measure'] if (r['layer'],r['rows'],r['split'])==(20,16,'tune')];assert len(jobs)==3
    template,full=layer(20);states={k:pager(template,k) for k in (64,96,128)}
    try:
        fixtures=[];rng=random.Random(873)
        for j in jobs:
            f=root/'route-fixtures-base.aybRML'/j['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==j['fixture_sha'];t=torch.load(f,weights_only=True);fixtures.append((t['x'].npu(),t['ids'].int().npu(),t['weights'].npu(),t['output'].npu()))
        x,ids,w=[torch.empty_like(z) for z in fixtures[0][:3]];top=SimpleNamespace(topk_ids=ids,topk_weights=w)
        def load(t):
            for buf,v in zip((x,ids,w),t[:3]):buf.copy_(v)
        load(fixtures[0]);graphs={};y={}
        for k,o in states.items():
            o(x,top);torch.npu.synchronize();g=torch.npu.NPUGraph()
            with torch.npu.graph(g):y[k]=o(x,top)
            graphs[k]=g
        native(x,ids,w,full);torch.npu.synchronize();g=torch.npu.NPUGraph()
        with torch.npu.graph(g):y[256]=native(x,ids,w,full)
        graphs[256]=g
        def replay(k):
            if k in states:reset(states[k])
            torch.npu.synchronize();samples=[]
            for t in fixtures:
                load(t);torch.npu.synchronize();begin=time.perf_counter_ns();graphs[k].replay();torch.npu.synchronize();samples.append((time.perf_counter_ns()-begin)/1000)
                assert torch.equal(y[k],t[3]),('frozen native output mismatch',k)
            return samples
        raw={k:[] for k in graphs};used={}
        for rep in range(110):
            order=list(graphs);rng.shuffle(order)
            for k in order:
                v=replay(k)
                if rep>=10:raw[k].append(v)
                if rep in (0,109) and k in states:used[k]=check(states[k]);assert states[k].step.item()==len(fixtures)*((128+k-1)//k)
        # Change IDs after capture; hit the exact 128-unique boundary, including a 96+32 split.
        load(fixtures[0]);ids.copy_(torch.arange(128,device=x.device,dtype=ids.dtype).reshape_as(ids));graphs[256].replay();torch.npu.synchronize()
        for k,o in states.items():reset(o);graphs[k].replay();torch.npu.synchronize();assert torch.equal(y[k],y[256]);check(o)
        rec={k:dict(raw_us=v,p50_sequence_us=statistics.median(map(sum,v)),p95_sequence_us=float(np.percentile(list(map(sum,v)),95))) for k,v in raw.items()}
        Path('/results/result.json').write_text(json.dumps(dict(fixture_sha=[r['fixture_sha'] for r in jobs],layer=20,rows=16,topk=8,fully_verified_slots=used,results=rec,scope='Graph replay to device completion on 3 successive real fixtures starting empty. 64/96/128-slot arms share the registered 256-expert host bank. Full native graph serves as output oracle. No model HBM or service speed claim.'),indent=2))
    finally:
        torch.npu.synchronize();template.host.clear()
        for bank in reversed(template.banks):bank.close()


if __name__=='__main__':main()
