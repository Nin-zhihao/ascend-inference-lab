"""Opt-in K service. NPU static hot table; CPU computes every cold route from W8 checkpoint."""
import json,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch,torch_npu
from sglang.srt.runtime_context import get_server_args
from .cpu_executor import CpuInt8Executor

FIELDS=('w13_weight','w13_weight_scale','w13_weight_offset','w2_weight','w2_weight_scale','w2_weight_offset')
_SHARED=None

def native(x, ids, weights, fields):
    n=fields[0].shape[0];ops=torch.ops.npu
    q,idx,counts,scale=ops.npu_moe_init_routing_v2(x,ids,active_num=ids.numel(),expert_num=n,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,n],quant_mode=1)
    counts=counts.to(torch.int64)
    def project(q,scale,w,s):
        return ops.npu_grouped_matmul([q],[w],scale=[s],per_token_scale=[scale],group_list=counts,split_item=2,group_type=0,group_list_type=1,output_dtype=x.dtype)[0]
    gu=project(q,scale,fields[0],fields[1]);aq,asc=ops.npu_dequant_swiglu_quant(gu,quant_mode=1,activate_left=True)
    down=project(aq,asc,fields[3],fields[4]);return ops.npu_moe_finalize_routing(down,skip1=None,skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=idx,export_for_source_row=ids,drop_pad_mode=2)

def native_hot_rows(x,mapped,fields):
    # Return unweighted route rows. Only selected hot entries enter the NPU GMM.
    flat=mapped.flatten(); pos=torch.where(flat>=0)[0]; n=flat.numel()
    routes=torch.zeros((n,x.shape[1]),device=x.device,dtype=x.dtype)
    if pos.numel():
        rows=x.index_select(0,pos//mapped.shape[1]); local=flat[pos,None]
        hot=native(rows,local,torch.ones_like(local,dtype=x.dtype),fields)
        routes.index_copy_(0,pos,hot)
    return routes

def finish_joint(routes,ret,ids,weights,x):
    # ret has exact BF16 route outputs in FP32 storage and zeros at hot positions.
    # Select explicitly to preserve signed zero and avoid another arithmetic step.
    mask,buf=ret
    routes=torch.where(mask.flatten()[:,None],buf.to(device=x.device,dtype=x.dtype).view_as(routes),routes)
    identity=torch.arange(ids.numel(),dtype=torch.int32,device=x.device)
    return torch.ops.npu.npu_moe_finalize_routing(routes.contiguous(),skip1=None,skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=identity,export_for_source_row=ids,drop_pad_mode=2)

class W8CpuLayer:
    def __init__(self,layer,k):
        global _SHARED
        a=get_server_args();assert a.tp_size==a.ep_size==1 and not a.speculative_algorithm and a.disable_cuda_graph
        assert type(layer.w13_scheme).__name__==type(layer.w2_scheme).__name__=='ModelSlimW8A8Int8MoE'
        self.layer=layer.layer_id
        if _SHARED is None:
            _SHARED=(CpuInt8Executor(a.model_path),json.loads(Path('/strata-policy.json').read_text())['rankings'],ThreadPoolExecutor(1))
        self.cpu,rankings,self.dispatch=_SHARED;ordered=rankings[str(self.layer)]; assert sorted(ordered)==list(range(256)) and 0<k<256
        hot=ordered[:k];self.hot=set(hot); dev=layer.w13_weight.device; selection=torch.tensor(hot,dtype=torch.int64,device=dev); self.table=torch.tensor([hot.index(e) if e in self.hot else -1 for e in range(256)],dtype=torch.int32,device=dev); self.fields=[];self.calls=0
        for name in FIELDS:
            field=getattr(layer,name).detach(); fmt=torch_npu.get_npu_format(field); assert fmt==(29 if name in ('w13_weight','w2_weight') else 2)
            dense=torch_npu.npu_format_cast(field,2) if fmt==29 else field; rows=dense.index_select(0,selection).contiguous(); slot=torch_npu.npu_format_cast(rows,29) if fmt==29 else rows
            setattr(layer,name,torch.nn.Parameter(slot,requires_grad=False));self.fields.append(slot)
        print(f'STRATA_K_STORE layer={self.layer} slots={k} cpu=vnni pcores={self.cpu.affinity} cache_budget={self.cpu.budget}',flush=True)
    def __call__(self,x,topk):
        ids=topk.topk_ids.int();weights=topk.topk_weights;parts=[];nr=0;h2d=0
        # Bound host activation / return buffers; never duplicate all cold weights.
        for start in range(0,len(x),32):
            xx=x[start:start+32];ii=ids[start:start+32];ww=weights[start:start+32];cpu_ids=ii.cpu();unique=cpu_ids.unique().tolist()
            if any(e<0 or e>=256 for e in unique):raise ValueError('unsupported masked routes')
            cold=sorted(set(unique)-self.hot); mapped=self.table[ii.long()];future=None
            if cold:future=self.dispatch.submit(self.cpu.run,self.layer,xx.cpu(),cpu_ids,cold);nr+=sum(int((cpu_ids==e).sum()) for e in cold)
            if future is None:
                hh=native(xx,mapped,ww,self.fields)
            else:
                hot_rows=native_hot_rows(xx,mapped,self.fields);ret=future.result()
                h2d+=ret.numel()*xx.element_size()
                hh=finish_joint(hot_rows,(mapped<0,ret.to(xx.dtype)),ii,ww,xx)
            parts.append(hh)
        self.calls+=1
        if self.layer==0 and (self.calls<=10 or self.calls%64==0):print(f'STRATA_K_FORWARD combine=native_joint call={self.calls} rows={len(x)} cold_routes={nr} return_bytes={h2d} cache_bytes={self.cpu.bytes}',flush=True)
        return parts[0] if len(parts)==1 else torch.cat(parts)