"""Frozen layer-0 W8: capture upstream device LRU -> six fields -> native dispatch/GMM/combine."""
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
        def paged():
            decide_kernel[(1,)](ids,weights,step,se,es,ages,src,dst,cnt,rid,rw,T=T,E=E,K=k,BLOCK_T=1<<(T-1).bit_length(),BLOCK_K=1<<(k-1).bit_length())
            triton_page_in(addr,dest,wd,src,dst,cnt,layout=layout);return native(x,rid,rw,slots)
        if os.environ.get('W8_FAULT_PROBE')=='1':
            from eager_slots_w8 import EagerSlots,split_waves
            control=EagerSlots(2); current_ids=ids.cpu().reshape(-1).tolist(); waves=split_waves(current_ids,2,E)
            result=torch.zeros_like(x,dtype=torch.float32); first=None; seen=[]
            def copy_one(field,e,v):
                paging.npu_copy_storage_h2d(slots[field],mapped[field].tensor[e:e+1],num_rows=1,slot_offset=v,non_blocking=True)
            for wave in waves:
                leases=control.acquire(wave.experts,copy_one,torch.npu.synchronize);control.validate(leases)
                first=first or leases
                # Each route gets a distinct row in this overflow-only reference path.
                tokens=[i//ids.shape[1] for i in wave.routes]; ranks=[i%ids.shape[1] for i in wave.routes]
                wt=weights[tokens,ranks].reshape(-1,1); mapped_ids=device([leases[current_ids[i]][0] for i in wave.routes]).reshape(-1,1)
                y=native(x[tokens],mapped_ids,wt,slots).float().cpu()
                for tok,contribution in zip(tokens,y):result[tok]+=contribution.npu()
                seen.extend(wave.routes)
            torch.npu.synchronize(); assert seen==list(range(T)); expected=native(x,ids,weights,full); error=(result-expected.float()).abs().max().item();assert torch.allclose(result,expected.float(),atol=.01,rtol=.01)
            try:control.validate(first)
            except RuntimeError:pass
            else:raise AssertionError('stale lease accepted')
            def fail(field,e,v):
                if field==3:raise OSError('injected partial copy')
                copy_one(field,e,v)
            absent=next(i for i in range(E) if i not in control.owners)
            try:control.acquire([absent],fail,torch.npu.synchronize)
            except OSError:torch.npu.synchronize()
            else:raise AssertionError('partial copy accepted')
            try:control.acquire([absent],copy_one,torch.npu.synchronize)
            except RuntimeError:pass
            else:raise AssertionError('poisoned executor reused')
            emit(event='overflow_replay',effective_slots=2,route_count=T,waves=len(waves),max_abs=error,stale_rejected=True,partial_copy_rejected=True)
        def reset():se.fill_(-1);es.fill_(-1);ages.zero_();step.zero_()
        full_y=native(x,ids,weights,full); eager=paged();torch.npu.synchronize(); assert torch.equal(eager,full_y); emit(event='eager',exact=True)
        print('capture',flush=True);ref_graph=torch.npu.NPUGraph(); graph=torch.npu.NPUGraph()
        with torch.npu.graph(ref_graph):ref=native(x,ids,weights,full)
        with torch.npu.graph(graph):yp=paged()
        reset(); resident=set()
        for j,t in enumerate(trace):
            x.copy_(t['x']);ids.copy_(t['ids']);weights.copy_(t['weights']);ref_graph.replay();graph.replay();torch.npu.synchronize()
            a=yp.cpu(); b=ref.cpu(); miss=len(set(t['ids'].flatten().tolist())-resident); assert cnt.item()==miss; resident=set(se.tolist())-{-1}
            assert torch.equal(a,b) and torch.allclose(b,t['output'],rtol=.01,atol=.01); assert torch.equal(se[rid.long()].cpu(),t['ids'].int());emit(event='real_replay',step=j,miss=miss,exact_vs_full=True,max_abs_vs_service=(b.float()-t['output'].float()).abs().max().item())
        # Isolate all-hit controller, no-op transfer and native compute with compact weights.
        ctrl=torch.npu.NPUGraph(); copy_only=torch.npu.NPUGraph(); compute=torch.npu.NPUGraph()
        with torch.npu.graph(ctrl):
            decide_kernel[(1,)](ids,weights,step,se,es,ages,src,dst,cnt,rid,rw,T=T,E=E,K=k,BLOCK_T=1<<(T-1).bit_length(),BLOCK_K=1<<(k-1).bit_length())
        ctrl.replay();torch.npu.synchronize();assert cnt.item()==0
        with torch.npu.graph(copy_only):triton_page_in(addr,dest,wd,src,dst,cnt,layout=layout)
        with torch.npu.graph(compute):isolated_y=native(x,rid,rw,slots)
        compute.replay();torch.npu.synchronize(); assert torch.equal(isolated_y,ref)
        for mode,gr in [('full',ref_graph),('decide_hit',ctrl),('copy_zero',copy_only),('slot_compute',compute),('hit',graph),('cold_start',graph)]:
            times=[]
            for i in range(110):
                if mode=='cold_start':reset()
                torch.npu.synchronize();st=time.perf_counter_ns();gr.replay();torch.npu.synchronize();dt=(time.perf_counter_ns()-st)/1000
                if i>=10:times.append(dt)
            if mode!='full':assert torch.equal(yp,ref)
            emit(event='timing',mode=mode,c=c,slots=k,misses=None if mode=='full' else cnt.item(),samples_us=times,p50_us=statistics.median(times),p95_us=float(np.percentile(times,95)))
        if os.environ.get('W8_PROFILE')=='1':
            capture=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU]);capture.start()
            for label,t in [('miss',trace[0]),('hit',trace[0]),('mixed',trace[1])]:
                x.copy_(t['x']);ids.copy_(t['ids']);weights.copy_(t['weights'])
                if label=='miss': reset()
                with torch.profiler.record_function('paged_w8_'+label): graph.replay();torch.npu.synchronize()
                emit(event='profile',phase=label,miss=cnt.item())
            capture.stop();capture.export_chrome_trace(out+'.trace.json')
    finally:
        for m in reversed(mapped):m.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('c',type=int);p.add_argument('k',type=int);p.add_argument('out');a=p.parse_args();run(a.c,a.k,a.out)
