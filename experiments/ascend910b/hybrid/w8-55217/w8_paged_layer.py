"""Opt-in single-device ModelSlim W8 paging. Bounded file-backed host storage, eager only."""
import json, mmap, os, shutil
from pathlib import Path
import acl
import torch
from sglang.kernels.ops.moe import paged_experts_npu as p
from sglang.kernels.ops.moe.eager_slots_w8 import EagerSlots
from sglang.srt.runtime_context import get_server_args

FIELDS=('w13_weight','w13_weight_scale','w13_weight_offset','w2_weight','w2_weight_scale','w2_weight_offset')

def native(x, ids, weights, fields):
    n=fields[0].shape[0];ops=torch.ops.npu
    q,idx,counts,scale=ops.npu_moe_init_routing_v2(x,ids,active_num=ids.numel(),expert_num=n,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,n],quant_mode=1)
    counts=counts.to(torch.int64)
    def project(q,scale,w,s):
        return ops.npu_grouped_matmul([q],[w],scale=[s],per_token_scale=[scale],group_list=counts,split_item=2,group_type=0,group_list_type=1,output_dtype=x.dtype)[0]
    gu=project(q,scale,fields[0],fields[1]);aq,asc=ops.npu_dequant_swiglu_quant(gu,quant_mode=1,activate_left=True)
    down=project(aq,asc,fields[3],fields[4]);return ops.npu_moe_finalize_routing(down,skip1=None,skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=idx,export_for_source_row=ids,drop_pad_mode=2)

_STAGING=None
def staging():
    global _STAGING
    if _STAGING is None: _STAGING=torch.empty(8<<20,dtype=torch.uint8,pin_memory=True)
    return _STAGING

class W8PagedLayer:
    def __init__(self,layer,k):
        args=get_server_args();assert args.tp_size==1 and args.ep_size==1 and not args.speculative_algorithm and args.disable_cuda_graph
        assert type(layer.w13_scheme).__name__==type(layer.w2_scheme).__name__=='ModelSlimW8A8Int8MoE'
        self.k=k;self.layer=layer.layer_id; self.ctl=EagerSlots(k); self.fields=[];self.host=[]; self.files=[];self.views=[]; self.calls=0
        fields=[getattr(layer,f).detach() for f in FIELDS];self.e=fields[0].shape[0];widths=[p.npu_row_nbytes(f) for f in fields];self.bytes=sum(widths)
        if not (0<k<self.e==256 and widths==[2097152,2048,4096,1048576,4096,8192]):raise ValueError((k,self.e,widths))
        root=Path('/strata-store'); need=self.e*self.bytes
        if shutil.disk_usage(root).free<need+2**30:raise MemoryError('host-store volume reserve')
        for name,f,width in zip(FIELDS,fields,widths):
            fh=(root/f'{self.layer}-{name}.nzrow').open('x+b');fh.truncate(width*self.e);view=mmap.mmap(fh.fileno(),0);host=torch.frombuffer(view,dtype=torch.uint8).reshape(self.e,width)
            self.files.append(fh);self.views.append(view);self.host.append(host)
            torch.npu.current_stream().synchronize(); buf=staging(); total=host.numel(); base=f.untyped_storage().data_ptr()
            for pos in range(0,total,len(buf)):
                count=min(total-pos,len(buf)); rc=acl.rt.memcpy(buf.data_ptr(),len(buf),base+pos,count,2)
                if rc: raise RuntimeError(f"physical D2H chunk {pos} failed: {rc}")
                host.view(-1)[pos:pos+count].copy_(buf[:count])
            view.flush();view.madvise(mmap.MADV_DONTNEED);os.posix_fadvise(fh.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            fmt=p.get_npu_format(f);slot=p.npu_alloc_opaque_slot_table((k,*f.shape[1:]),f.dtype,f.device,fmt) if fmt==29 else torch.empty_like(f[:k]); assert p.npu_row_nbytes(slot)==width
            setattr(layer,name,torch.nn.Parameter(slot,requires_grad=False));self.fields.append(slot)
        print(f'STRATA_STORE layer={self.layer} slots={k} bytes={need} backend=acl_sync_mmap',flush=True)

    def __call__(self,x,topk):
        ids=topk.topk_ids.int();weights=topk.topk_weights; flat=ids.detach().cpu().flatten().tolist();distinct=list(dict.fromkeys(flat));assert min(distinct)>=0 and max(distinct)<self.e
        misses=0;ys=None
        def copy(j,e,v):
            nonlocal misses
            row=self.host[j][e]; buf=staging()[:row.numel()]; buf.copy_(row); p.npu_copy_storage_h2d(self.fields[j],buf.view(1,-1),num_rows=1,slot_offset=v)
            misses+=int(j==0)
        if len(distinct)<=self.k:
            lease=self.ctl.acquire(distinct,copy,torch.npu.synchronize);self.ctl.validate(lease)
            remap=torch.tensor([lease[e][0] for e in flat],dtype=torch.int32,device=x.device).view_as(ids)
            ys=native(x,remap,weights,self.fields)
        else:
            # Keep original global permutation; split GMM on expert boundaries only.
            # Return all unweighted route rows to a single native finalizer.
            from collections import Counter
            ops=torch.ops.npu; freq=Counter(flat)
            q,idx,counts,sc=ops.npu_moe_init_routing_v2(x,ids,active_num=ids.numel(),expert_num=self.e,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,self.e],quant_mode=1)
            results=[];base=0; track=getattr(self,"track_overflow_slots",False)
            if not track:self.ctl=EagerSlots(self.k)
            for lo in range(0,self.e,self.k):
                hi=min(lo+self.k,self.e);active=[e for e in range(lo,hi) if freq[e]];n=sum(freq[e] for e in active)
                if not n:continue
                if track:
                    lease=self.ctl.install_at({e:e-lo for e in active},copy,torch.npu.synchronize);self.ctl.validate(lease)
                else:
                    for e in active:
                        for j in range(6):copy(j,e,e-lo)
                sizes=counts[lo:hi].long()
                if len(sizes)<self.k:sizes=torch.nn.functional.pad(sizes,(0,self.k-len(sizes)))
                def gmm(v,vs,j):
                    return ops.npu_grouped_matmul([v],[self.fields[j]],scale=[self.fields[j+1]],per_token_scale=[vs],group_list=sizes,split_item=2,group_type=0,group_list_type=1,output_dtype=x.dtype)[0]
                gu=gmm(q[base:base+n],sc[base:base+n],0)
                aq,asc=ops.npu_dequant_swiglu_quant(gu,quant_mode=1,activate_left=True)
                results.append(gmm(aq,asc,3));base+=n
            assert base==len(flat)
            ys=ops.npu_moe_finalize_routing(torch.cat(results),skip1=None,skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=idx,export_for_source_row=ids,drop_pad_mode=2)
        self.calls+=1
        if self.layer==0 and (self.calls<=10 or self.calls%64==0):print(f'STRATA_FORWARD layer=0 call={self.calls} rows={len(x)} misses={misses} bytes={misses*self.bytes} backend=acl_sync_mmap',flush=True)
        return ys.to(x.dtype)
