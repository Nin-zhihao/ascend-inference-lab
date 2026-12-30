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

from .mapped_bank_w8 import MappedBank, admit_layer
from sglang.kernels.ops.moe.fast_decide import fast_decide
from sglang.kernels.ops.moe.compact_page_in import compact_page_in

class W8PagedLayer:
    def __init__(self,layer,k):
        args=get_server_args();assert args.tp_size==1 and args.ep_size==1 and not args.speculative_algorithm 
        assert type(layer.w13_scheme).__name__==type(layer.w2_scheme).__name__=='ModelSlimW8A8Int8MoE'
        schedule=os.environ.get('STRATA_W8_SLOT_PLAN')
        if schedule:
            from .w8_slot_schedule import read_schedule
            k=read_schedule(schedule,os.environ.get('STRATA_W8_SLOT_PLAN_SHA256'),k)[layer.layer_id]
        self.k=k;self.layer=layer.layer_id; self.ctl=EagerSlots(k); self.fields=[];self.host=[]; self.files=[];self.views=[]; self.calls=0
        self.device_pager=os.environ.get('STRATA_W8_DEVICE_PAGER','0')=='1'
        self.keep_prefill=os.environ.get('STRATA_W8_PUBLISH_PREFILL','0')=='1'
        if self.keep_prefill and not self.device_pager:raise ValueError('prefill handoff requires device pager')
        if not self.device_pager and not args.disable_cuda_graph:raise ValueError('host pager requires eager')
        self.ring=None
        if os.environ.get('STRATA_W8_STAGE_RING','0')=='1':
            if self.device_pager:raise ValueError('stage ring is only for the eager host pager')
            from .w8_stage_ring import get_ring
            self.ring=get_ring()
        self.banks=[]
        from .w8_contract import validate_w8
        fields=[getattr(layer,f).detach() for f in FIELDS];self.e=fields[0].shape[0]
        if any(getattr(layer,name,None) is not None for name in ('w13_scale_bias','w2_scale_bias')):raise ValueError('W4 scale bias is not a W8 field')
        desc={name:dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),format=p.get_npu_format(t),storage_bytes=p.npu_storage_nbytes(t),storage_offset=t.storage_offset()) for name,t in zip(FIELDS,fields)}
        widths=list(validate_w8((type(layer.w13_scheme).__name__,type(layer.w2_scheme).__name__),desc,k));self.bytes=sum(widths)
        if not (0<k<self.e==256 and widths==[2097152,2048,4096,1048576,4096,8192]):raise ValueError((k,self.e,widths))
        root=Path('/strata-store'); need=self.e*self.bytes
        if self.device_pager:admit_layer(need,self.layer)
        if not self.device_pager and shutil.disk_usage(root).free<need+2**30:raise MemoryError('host-store volume reserve')
        for name,f,width in zip(FIELDS,fields,widths):
            if self.device_pager:
                bank=MappedBank(self.e,width);self.banks.append(bank);host=bank.tensor
            else:
                fh=(root/f'{self.layer}-{name}.nzrow').open('x+b');fh.truncate(width*self.e);view=mmap.mmap(fh.fileno(),0);host=torch.frombuffer(view,dtype=torch.uint8).reshape(self.e,width)
                self.files.append(fh);self.views.append(view)
            self.host.append(host)
            torch.npu.current_stream().synchronize(); buf=staging(); total=host.numel(); base=f.untyped_storage().data_ptr()
            for pos in range(0,total,len(buf)):
                count=min(total-pos,len(buf)); rc=acl.rt.memcpy(buf.data_ptr(),len(buf),base+pos,count,2)
                if rc: raise RuntimeError(f"physical D2H chunk {pos} failed: {rc}")
                host.view(-1)[pos:pos+count].copy_(buf[:count])
            if self.device_pager:bank.register()
            else:view.flush();view.madvise(mmap.MADV_DONTNEED);os.posix_fadvise(fh.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            fmt=p.get_npu_format(f);slot=p.npu_alloc_opaque_slot_table((k,*f.shape[1:]),f.dtype,f.device,fmt) if fmt==29 else torch.empty_like(f[:k]); assert p.npu_row_nbytes(slot)==width
            setattr(layer,name,torch.nn.Parameter(slot,requires_grad=False));self.fields.append(slot)
        if self.device_pager:
            dev=self.fields[0].device
            vec=lambda vals,dt=torch.int32:torch.tensor(vals,device=dev,dtype=dt)
            self.src=vec([0]*k);self.dst=torch.empty_like(self.src);self.cnt=vec([0]);self.se=vec([-1]*k);self.es=vec([-1]*self.e);self.ages=vec([0]*k);self.step=vec([0])
            self.hosts=vec([b.dva for b in self.banks],torch.int64);self.slots=vec([w.untyped_storage().data_ptr() for w in self.fields],torch.int64);self.widths=vec(widths,torch.int64);self.layout=[(w//4,4) for w in widths]
        print(f'STRATA_STORE layer={self.layer} slots={k} bytes={need} backend={"acl_mapped_device" if self.device_pager else ("acl_ring_async" if self.ring is not None else "acl_sync_mmap")}',flush=True)

    def __call__(self,x,topk):
        ids=topk.topk_ids.int();weights=topk.topk_weights
        if self.device_pager and 0<ids.numel()<=self.k:
            T=ids.numel();rid=torch.empty_like(ids);rw=torch.empty_like(weights)
            fast_decide[(1,)](ids,weights,self.step,self.se,self.es,self.ages,self.src,self.dst,self.cnt,rid,rw,T=T,E=self.e,K=self.k,BLOCK_T=1<<(T-1).bit_length(),BLOCK_K=1<<(self.k-1).bit_length())
            compact_page_in(self.hosts,self.slots,self.widths,self.src,self.dst,self.cnt,layout=self.layout)
            return native(x,rid,rw,self.fields)
        if self.device_pager:
            # Host-driven prefill overwrites slots. Invalidate BOTH ownership views
            # before using this path; the next captured decode must see no stale IDs.
            self.se.fill_(-1);self.es.fill_(-1);self.ages.zero_();self.step.zero_();self.ctl=EagerSlots(self.k)
        flat=ids.detach().cpu().flatten().tolist();distinct=list(dict.fromkeys(flat));assert min(distinct)>=0 and max(distinct)<self.e
        admitted=[-1]*self.k if self.keep_prefill else None
        misses=0;ys=None
        def copy(j,e,v):
            nonlocal misses
            if self.ring is not None:
                if j==0:self.ring.enqueue(self.host,self.fields,e,v)
            else:
                row=self.host[j][e]; buf=staging()[:row.numel()]; buf.copy_(row); p.npu_copy_storage_h2d(self.fields[j],buf.view(1,-1),num_rows=1,slot_offset=v)
            if j==5 and admitted is not None:admitted[v]=e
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
            results=[];base=0; self.ctl=EagerSlots(self.k)
            for lo in range(0,self.e,self.k):
                hi=min(lo+self.k,self.e);active=[e for e in range(lo,hi) if freq[e]];n=sum(freq[e] for e in active)
                if not n:continue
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
        if admitted is not None:
            from .w8_prefill_ownership import publish
            publish(self,admitted)
        self.calls+=1
        if self.layer==0 and (self.calls<=10 or self.calls%64==0):print(f'STRATA_FORWARD layer=0 call={self.calls} rows={len(x)} misses={misses} bytes={misses*self.bytes} backend={"acl_ring_async" if self.ring is not None else "acl_sync_mmap"} retained={sum(e>=0 for e in admitted) if admitted is not None else 0}',flush=True)
        return ys.to(x.dtype)
