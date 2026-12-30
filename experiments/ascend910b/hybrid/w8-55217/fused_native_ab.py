"""Paired same-state randomized six-gather / fused-gather / resident graph measurements."""
import argparse,json,time,statistics,os
from pathlib import Path
import numpy as np
import torch,torch_npu
from acl_mapped_rows import MappedRows
from paged_experts_npu_policy import decide_kernel
from paged_experts_npu_gather import triton_page_in
import paged_experts_npu as paging
from w8_store import ExpertStore
if os.environ.get("W8_FAST_HIT")=="1":
    from fast_decide import fast_decide as decide_kernel
if os.environ.get("W8_COMPACT")=="1":
    from compact_page_in import compact_page_in as triton_page_in


def native(x,ids,weights,f):
    n=f[0].shape[0]
    q,idx,counts,scale=torch_npu.npu_moe_init_routing_v2(x,ids,active_num=ids.numel(),expert_num=n,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,n],quant_mode=1)
    counts=counts.to(torch.int64)
    def project(q,scale,w,s):
        return torch_npu.npu_grouped_matmul([q],[w],scale=[s],per_token_scale=[scale],group_list=counts,split_item=2,group_type=0,group_list_type=1,output_dtype=x.dtype)[0]
    gu=project(q,scale,f[0],f[1]); aq,asc=torch_npu.npu_dequant_swiglu_quant(gu,quant_mode=1,activate_left=True)
    down=project(aq,asc,f[3],f[4]);return torch_npu.npu_moe_finalize_routing(down,skip1=None,skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=idx,export_for_source_row=ids,drop_pad_mode=2)


def run(c,k,out):
    torch.npu.config.allow_internal_format=True;torch.npu.set_device(0); dev=torch.device('npu:0'); E=256
    root=Path('/probe/b0-eager-w8-statefix.vxbUdO'); trace=[torch.load(root/f'route-c{c}-00-{i:03}.pt',weights_only=True) for i in (2,3,4)]; assert all(t['x'].shape==(c,2048) for t in trace);T=c*8;assert T<=k
    full=[];slots=[];mapped=[];widths=[];layout=[]
    def device(vals,dtype=torch.int32):return torch.tensor(vals,device=dev,dtype=dtype)
    def emit(**kw):
        with open(out,'a') as h: h.write(json.dumps(kw)+'\n')
    print('loading checkpoint layer',flush=True)
    store=ExpertStore('/model'); g=[store.expert(0,e) for e in range(E)]
    try:
        for names in [('gate_proj','up_proj'),('down_proj',)]:
            mat=torch.from_numpy(np.stack([np.concatenate([z[n][0] for n in names]).T for z in g])).contiguous();sc=torch.from_numpy(np.stack([np.concatenate([z[n][1] for n in names]) for z in g])).bfloat16().npu()
            for f in [torch_npu.npu_format_cast(mat.npu(),29),sc,torch.zeros_like(sc,dtype=torch.float32)]:
                width=paging.npu_row_nbytes(f); fmt=torch_npu.get_npu_format(f); buf=torch.empty((E,width),dtype=torch.uint8);paging.npu_copy_storage_d2h(buf,f)
                slot=paging.npu_alloc_opaque_slot_table((k,*f.shape[1:]),f.dtype,dev,fmt) if fmt==29 else torch.empty_like(f[:k]); assert paging.npu_row_nbytes(slot)==width
                mapped.append(MappedRows(buf));widths.append(width);layout.append((width//4,4));full.append(f);slots.append(slot)
        del g,buf,mat; store.close()
        assert sum(widths)==3164160
        src=device([0]*k);dst=torch.empty_like(src);cnt=device([0]); se=device([-1]*k);es=device([-1]*E);ages=device([0]*k);step=device([0]); addr=device([m.address for m in mapped],torch.int64);dest=device([s.untyped_storage().data_ptr() for s in slots],torch.int64);wd=device(widths,torch.int64)
        x=trace[0]['x'].npu();ids=trace[0]['ids'].int().npu();weights=trace[0]['weights'].npu(); rid=torch.empty_like(ids);rw=torch.empty_like(weights)
        import random
        from compact_page_in import compact_page_in
        from fused_page_in_w8 import fused_page_in
        from fast_decide import fast_decide
        def bind(fn):
            # Keep all mutable LRU state disjoint between modes. The physical slots
            # are shared only after loading the identical payload for the same route.
            state=[t.clone() for t in (step,se,es,ages,src,dst,cnt,rid,rw)]
            def call():
                st,ss,ee,ag,sc,ds,n,ids2,w2=state
                fast_decide[(1,)](ids,weights,st,ss,ee,ag,sc,ds,n,ids2,w2,T=T,E=E,K=k,BLOCK_T=1<<(T-1).bit_length(),BLOCK_K=1<<(k-1).bit_length())
                fn(addr,dest,wd,sc,ds,n,layout=layout);return native(x,ids2,w2,slots)
            call();torch.npu.synchronize();g=torch.npu.NPUGraph()
            with torch.npu.graph(g):result=call()
            return g,state,result
        arms={name:bind(fn) for name,fn in [('six',compact_page_in),('one',fused_page_in)]};gfull=torch.npu.NPUGraph()
        with torch.npu.graph(gfull):ref=native(x,ids,weights,full)
        def load(t):x.copy_(t['x']);ids.copy_(t['ids']);weights.copy_(t['weights'])
        def clear(s):s[0].zero_();s[1].fill_(-1);s[2].fill_(-1);s[3].zero_()
        recipe={'hit':(0,0),'mixed':(0,1),'cold':(None,2)};rng=random.Random(9217)
        for scenario,(prior,nxt) in recipe.items():
            t=trace[nxt];wanted=set(t['ids'].flatten().tolist());old=set() if prior is None else set(trace[prior]['ids'].flatten().tolist());miss=len(wanted-old);assert (miss==0)==(scenario=='hit');samples={name:[] for name in ('six','one','full')};order=list(samples)
            for it in range(110):
                rng.shuffle(order)
                for name in order:
                    if name!='full':
                        graph,state,result=arms[name];clear(state)
                        if prior is not None:load(trace[prior]);graph.replay()
                    else:graph,result=gfull,ref
                    load(t);torch.npu.synchronize();start=time.perf_counter_ns();graph.replay();torch.npu.synchronize();elapsed=(time.perf_counter_ns()-start)/1000
                    if it>=10:samples[name].append(elapsed)
                    if name!='full' and it in (0,109):
                        gfull.replay();torch.npu.synchronize();assert torch.equal(result,ref) and torch.allclose(result.cpu(),t['output'],rtol=.01,atol=.01);assert state[6].item()==miss and torch.equal(state[1][state[7].long()].cpu(),t['ids'].int())
            emit(event='fused_ab',scope='graph replay through device completion; identical target and reset/warmup excluded',c=c,slots=k,scenario=scenario,miss=miss,logical_bytes=miss*sum(widths),cases={name:dict(p50_us=statistics.median(v),p95_us=float(np.percentile(v,95)),samples_us=v) for name,v in samples.items()})
    finally:
        for m in reversed(mapped):m.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('c',type=int);p.add_argument('k',type=int);p.add_argument('out');a=p.parse_args();run(a.c,a.k,a.out)
