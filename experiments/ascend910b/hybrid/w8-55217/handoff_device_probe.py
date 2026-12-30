"""Exercise production prefill publication, not just Python page-table simulation."""
import argparse,hashlib,json,time,statistics
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch,torch_npu
from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import W8PagedLayer,FIELDS,native
from sglang.srt.hardware_backend.npu.moe.mapped_bank_w8 import MappedBank
from sglang.kernels.ops.moe import paged_experts_npu as paging
from sglang.kernels.ops.moe.eager_slots_w8 import EagerSlots
from sglang.srt.hardware_backend.npu.moe.w8_prefill_ownership import tables


def layer(lid):
    obj=W8PagedLayer.__new__(W8PagedLayer);obj.layer=lid;obj.e=256;obj.k=128;obj.bytes=3164160;obj.fields=[];obj.host=[];obj.banks=[];obj.device_pager=True;obj.calls=0;obj.ctl=EagerSlots(128);full=[];widths=[];dev=torch.device('npu:0');vec=lambda a,dt=torch.int32:torch.tensor(a,dtype=dt,device=dev)
    inv=Path('/probe/b0-eager-w8-statefix.vxbUdO/experts-228.jsonl');r,=[j for s in inv.read_text().splitlines() if (j:=json.loads(s))['layer']==lid]
    for name in FIELDS:
        f=r['fields'][name];size=f['storage_bytes'];width=size//256;path=Path('/store')/f'{lid}-{name}.nzrow';assert path.stat().st_size==size;bank=MappedBank(256,width);bank.tensor.copy_(torch.from_file(str(path),size=size,dtype=torch.uint8).reshape_as(bank.tensor));bank.register();obj.host.append(bank.tensor);obj.banks.append(bank);widths.append(width)
        dt=getattr(torch,f['dtype'].split('.')[-1]);alloc=lambda n:paging.npu_alloc_opaque_slot_table((n,*f['shape'][1:]),dt,dev,29) if f['format']==29 else torch.empty((n,*f['shape'][1:]),dtype=dt,device=dev)
        ff=alloc(256);full.append(ff);obj.fields.append(alloc(128));assert paging.npu_row_nbytes(ff)==width
        for i in range(0,256,2):paging.npu_copy_storage_h2d(ff,bank.tensor[i:i+2],slot_offset=i,num_rows=2)
    obj.src=vec([0]*128);obj.dst=torch.empty_like(obj.src);obj.cnt=vec([0]);obj.se=vec([-1]*128);obj.es=vec([-1]*256);obj.ages=vec([0]*128);obj.step=vec([0]);obj.hosts=vec([b.dva for b in obj.banks],torch.int64);obj.slots=vec([s.untyped_storage().data_ptr() for s in obj.fields],torch.int64);obj.widths=vec(widths,torch.int64);obj.layout=[(w//4,4) for w in widths];return obj,full

def go(root,lid,results):
    obj,full=layer(lid);dev=torch.device('npu:0');steps=[json.loads(i) for i in (root/'actual-steps.jsonl').read_text().splitlines()];
    try:
        for c in (8,16):
            bn=f'heldout-c{c}';ar=[s for s in steps if s['batch']==bn];d=next(s['step'] for s in ar if s['mode']=='DECODE');assert ar[d-1]['mode']=='EXTEND';load=lambda i:torch.load(root/f'{bn}.l{lid:02}.s{i:03}.pt',weights_only=True);p,t=load(d-1),load(d);ids=p['ids'];pref=SimpleNamespace(topk_ids=ids.npu(),topk_weights=p['weights'].npu());dec=SimpleNamespace(topk_ids=t['ids'].npu(),topk_weights=t['weights'].npu());x=t['x'].npu();assert len(x)==c
            # The frozen fixture stores large prefill IDs/weights only. Use seeded
            # BF16 prefill activations and verify against full native on those inputs.
            q=torch.randn((len(ids),2048),generator=torch.Generator().manual_seed(416+lid),dtype=torch.bfloat16).npu();pref_ref=native(q,pref.topk_ids.int(),pref.topk_weights,full);dec_ref=native(x,dec.topk_ids.int(),dec.topk_weights,full);assert torch.allclose(dec_ref.cpu(),t['output'],atol=.01,rtol=.01);unique=list(dict.fromkeys(ids.flatten().tolist()));owners=[-1]*128
            if len(unique)<=128:owners[:len(unique)]=unique
            else:
                for e in sorted(unique):owners[e%128]=e
            # Warm/capture decode before host fallback (mutable tensors retain addresses).
            obj.keep_prefill=False;obj(x,dec);torch.npu.synchronize();graph=torch.npu.NPUGraph()
            with torch.npu.graph(graph):y=obj(x,dec)
            snap=tuple(z.data_ptr() for z in (obj.se,obj.es,obj.ages,obj.step,obj.cnt));target=set(t['ids'].flatten().tolist());records={}
            for keep in (False,True):
                obj.keep_prefill=keep;py=obj(q,pref);torch.npu.synchronize();assert torch.equal(py,pref_ref);want=owners if keep else [-1]*128;assert obj.se.cpu().tolist()==want and obj.es.cpu().tolist()==tables(want,256)[1];assert snap==tuple(z.data_ptr() for z in (obj.se,obj.es,obj.ages,obj.step,obj.cnt));
                def verify_bytes(owners):
                    used=[(v,e) for v,e in enumerate(owners) if e>=0];total=0
                    for field,host in zip(obj.fields,obj.host):
                        width=paging.npu_row_nbytes(field);buf=torch.empty((128,width),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(buf,field)
                        for v,e in used:assert torch.equal(buf[v],host[e]),(lid,c,v,e)
                        total+=len(used)*width;del buf
                    return total
                before_bytes=verify_bytes(want) if keep else 0
                start=time.perf_counter_ns();graph.replay();torch.npu.synchronize();us=(time.perf_counter_ns()-start)/1000;miss=len(target-set(want));assert miss==obj.cnt.item() and torch.equal(y,dec_ref);after=obj.se.cpu().tolist();assert obj.es.cpu().tolist()==tables(after,256)[1];after_bytes=verify_bytes(after);records[str(keep)]=dict(misses=miss,logical_bytes=miss*obj.bytes,first_decode_us=us,exact_prefill=True,exact_decode=True,checked_forward_reverse_tables=True,prefill_physical_bytes_verified=before_bytes,decode_physical_bytes_verified=after_bytes)
            row=dict(layer=lid,c=c,prefill_tokens=len(ids),prefill_unique=len(unique),scenario='real heldout routes and decode activation, seeded prefill activation; graph replay after production host branch, timing one observation only',tests=records);results.write(json.dumps(row)+'\n');results.flush()
    finally:
        obj.host.clear();torch.npu.synchronize()
        for b in reversed(obj.banks):b.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fixtures',type=Path);p.add_argument('out',type=Path);a=p.parse_args();torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    with a.out.open('x') as out:
        for lid in (0,10,20,30,39):go(a.fixtures,lid,out);torch.npu.empty_cache()
