"""Compare registered asynchronous prefill waves to the original synchronous path."""
import json,os,statistics,sys,time
from pathlib import Path
from types import SimpleNamespace
import torch,torch_npu
from handoff_device_probe import layer
from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import native
from sglang.srt.hardware_backend.npu.moe.w8_registered_wave import runs
from sglang.kernels.ops.moe import paged_experts_npu as paging


def main():
    root, dst = map(Path, sys.argv[1:]);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True;torch.set_num_threads(1)
    lid=10;f=torch.load(root/f'prefill-l{lid:02}.pt',weights_only=True);x=f['x'].npu();ids=f['ids'].int();w=f['weights'].npu();tk=SimpleNamespace(topk_weights=w,topk_ids=ids.npu())
    obj,full=layer(lid);obj.ring=None;obj.keep_prefill=True
    try:
        ref=native(x,tk.topk_ids,w,full);assert torch.equal(ref.cpu(),f['output']);distinct=sorted(set(ids.flatten().tolist()));assert len(distinct)>obj.k
        chunks=[[e for e in distinct if lo<=e<lo+obj.k] for lo in range(0,obj.e,obj.k)]; normal=6*len(distinct);bulk=6*sum(len(list(runs(c))) for c in chunks if c)
        owners=[-1]*obj.k
        for e in distinct:owners[e%obj.k]=e
        def physical():
            assert obj.se.tolist()==owners and obj.es.tolist()==[owners.index(e) if e in owners else -1 for e in range(256)]
            for host,field in zip(obj.host,obj.fields,strict=True):
                width=paging.npu_row_nbytes(field);buf=torch.empty((obj.k,width),dtype=torch.uint8,pin_memory=True);paging.npu_copy_storage_d2h(buf,field)
                for slot,e in enumerate(owners):
                    if e>=0:assert torch.equal(buf[slot],host[e])
        gather=os.environ.get('W8_COMPARE_GATHER')=='1';arms=('bulk','gather') if gather else ('sync','bulk');samples={k:[] for k in arms};obs={}
        for it in range(110):
            for k in (arms if it%2==0 else arms[::-1]):
                obj.bulk_prefill=(k=='bulk');obj.gather_prefill=(k=='gather');torch.npu.synchronize();start=time.perf_counter_ns();y=obj(x,tk);torch.npu.synchronize();us=(time.perf_counter_ns()-start)/1000
                if it>=10:samples[k].append(us)
                assert torch.equal(y,ref)
                if it in (0,109):physical()
        for k,v in samples.items():obs[k]=dict(p50_us=statistics.median(v),p95_us=statistics.quantiles(v,n=100,method='inclusive')[94],samples_us=v)
        dst.write_text(json.dumps(dict(layer=lid,rows=len(x),experts=len(distinct),transferred_per_arm_bytes=len(distinct)*obj.bytes,arms=arms,planned_copy_submissions={k:dict(sync=normal,bulk=bulk,gather=6*sum(bool(c) for c in chunks))[k] for k in arms},submission_count_scope='ACL submissions or six gather kernels per nonempty wave; excludes route descriptor updates',timing=obs,speedup=obs[arms[0]]['p50_us']/obs[arms[1]]['p50_us'],warmups=10,samples=100,exact_all=True,physical_all_fields=True),indent=2))
    finally:
        obj.host.clear();torch.npu.synchronize()
        for bank in reversed(obj.banks):bank.close()


if __name__=='__main__':main()
