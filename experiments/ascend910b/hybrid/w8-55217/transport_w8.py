"""One-expert W8 physical-row transport ablation. Verify two swapped experts, six fields."""
import json, time
from acl_mapped_rows import MappedRows
from pathlib import Path
import numpy as np
import torch, torch_npu
import paged_experts_npu as paging
from paged_experts_npu_gather import triton_page_in
from w8_dot_test import load_expert


def main():
    torch.npu.config.allow_internal_format = True
    device = torch.device('npu:0'); torch.npu.set_device(device)
    groups = [load_expert(Path('/model'), 0, e) for e in (0, 113, 238)]
    source=[]; slots=[]; host=[]; layout=[]; sizes=[]
    for key in ('w13','w2'):
        w, s = [], []
        for g in groups:
            proj = ('gate_proj','up_proj') if key=='w13' else ('down_proj',)
            w.append(np.concatenate([g[k][0] for k in proj]).T.copy()); s.append(np.concatenate([g[k][1] for k in proj]))
        for field in [torch_npu.npu_format_cast(torch.from_numpy(np.stack(w)).npu(),29),torch.from_numpy(np.stack(s)).bfloat16().npu(),torch.zeros((len(groups),len(s[0])),device=device)]:
            width=paging.npu_row_nbytes(field); sizes.append(width); fmt=torch_npu.get_npu_format(field)
            out=paging.npu_alloc_opaque_slot_table((2,*field.shape[1:]),field.dtype,device,fmt) if fmt==29 else torch.empty_like(field[:2])
            assert paging.npu_row_nbytes(out)==width and torch_npu.get_npu_format(out)==fmt
            h=paging.alloc_pinned_npu_host((len(groups),width),torch.uint8); paging.npu_copy_storage_d2h(h,field)
            source.append(field); host.append(h); slots.append(out); layout.append((width//4,4))
    assert sum(sizes)==3164160
    dev=lambda vals,dtype:torch.tensor(vals,device=device,dtype=dtype)
    src=dev([1,0],torch.int32); dst=dev([0,1],torch.int32); cnt=dev([2],torch.int32)
    results={}
    for backend in ('sync','pinned_async','triton_mapped','acl_v2_mapped'):
        mapped=[]
        try:
            if backend in ('triton_mapped','acl_v2_mapped'):
                if backend=='acl_v2_mapped':
                    for h in host: mapped.append(MappedRows(h))
                addresses=dev([m.address for m in mapped] if mapped else [paging.npu_host_device_pointer(h) for h in host],torch.int64)
                dest=dev([s.untyped_storage().data_ptr() for s in slots],torch.int64); widths=dev(sizes,torch.int64)
            for s in slots: s.fill_(41)
            torch.npu.synchronize()
            times=[]
            for i in range(110):
                begin=time.perf_counter_ns()
                if backend in ('triton_mapped','acl_v2_mapped'):
                    triton_page_in(addresses,dest,widths,src,dst,cnt,layout=layout)
                else:
                    for row in (0,1):
                        for h,s in zip(host,slots): paging.npu_copy_storage_h2d(s,h[1-row:2-row],num_rows=1,slot_offset=row,non_blocking=backend=='pinned_async')
                torch.npu.synchronize()
                if i>=10: times.append((time.perf_counter_ns()-begin)/1000)
            for h,s in zip(host,slots):
                actual=torch.empty_like(h[:2]); paging.npu_copy_storage_d2h(actual,s)
                assert torch.equal(actual,h[[1,0]]), 'physical bytes differ'
            results[backend]=dict(samples=100,physical_equal=True,p50_us=float(np.median(times)),p95_us=float(np.percentile(times,95)))
            if backend=='acl_v2_mapped':
                # Capture only page-in. Mutate device source/count in place across replays.
                graph=torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    triton_page_in(addresses,dest,widths,src,dst,cnt,layout=layout)
                state=[1,0]; records=[]
                for order,n in [([0,1],2),([1,0],0),([1,0],1),([1,0],2)]:
                    src.copy_(dev(order,torch.int32)); cnt.fill_(n)
                    graph.replay(); torch.npu.synchronize(); state[:n]=order[:n]
                    for h,s in zip(host,slots):
                        actual=torch.empty_like(h[:2]); paging.npu_copy_storage_d2h(actual,s)
                        assert torch.equal(actual,h[state]), 'stale or wrong graph page-in'
                    records.append(dict(source=order,count=n,slots=list(state)))
                results[backend]['graph_replay_checked']=records
                # Include upstream device LRU in capture. Each logical expert is a real
                # checkpoint expert; indices 0/1/2 here select this bounded fixture.
                from paged_experts_npu_policy import decide_kernel
                logical=dev([0,1],torch.int32); weights=dev([0.25,0.75],torch.float32)
                se=dev([-1,-1],torch.int32); es=dev([-1]*len(groups),torch.int32)
                ages=dev([0,0],torch.int32); step=dev([0],torch.int32)
                ids=torch.empty_like(logical); rw=torch.empty_like(weights)
                def plan_copy():
                    decide_kernel[(1,)](logical,weights,step,se,es,ages,src,dst,cnt,ids,rw,
                                        T=2,E=len(groups),K=2,BLOCK_T=2,BLOCK_K=2)
                    triton_page_in(addresses,dest,widths,src,dst,cnt,layout=layout)
                plan_copy(); torch.npu.synchronize(); full=torch.npu.NPUGraph()
                with torch.npu.graph(full): plan_copy()
                se.fill_(-1); es.fill_(-1); ages.zero_(); step.zero_()
                replay=[]
                for order,misses in [([0,1],2),([1,0],0),([2,2],1),([0,1],1),([-1,1],0)]:
                    logical.copy_(dev(order,torch.int32)); full.replay(); torch.npu.synchronize()
                    state=se.tolist(); got=ids.tolist(); actual_weights=rw.tolist()
                    assert cnt.item()==misses,(order,cnt.item(),state)
                    for i,e in enumerate(order):
                        assert (e<0 and actual_weights[i]==0) or (state[got[i]]==e and actual_weights[i]==weights[i].item())
                    for h,s in zip(host,slots):
                        actual=torch.empty_like(h[:2]); paging.npu_copy_storage_d2h(actual,s)
                        assert torch.equal(actual,h[state])
                    replay.append(dict(logical=order,misses=misses,slots=state,remap=got,weights=actual_weights))
                results[backend]['device_lru_graph']=replay
        except Exception as exc:
            results.setdefault(backend,{})['error']=repr(exc)
            if backend != "triton_mapped": break
        finally:
            for m in reversed(mapped): m.close()
    print(json.dumps(dict(bytes_per_step=2*sum(sizes),row_bytes=sizes,results=results),indent=2))

if __name__=='__main__': main()
