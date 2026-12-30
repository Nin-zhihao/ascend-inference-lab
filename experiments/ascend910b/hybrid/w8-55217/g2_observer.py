"""One eager diagnostic hook, fail closed on unknown pool layouts and cross-class aliasing."""
from dataclasses import fields
import json,os,time,collections
from pathlib import Path
import torch,torch_npu

import hashlib,json,sys
from pathlib import Path
NAMES=('sglang.srt.layers.quantization.modelslim.modelslim','sglang.srt.layers.moe.fused_moe_triton.layer','sglang.srt.hardware_backend.npu.moe.w8_paged_layer','sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent_decode_optimized')
def save(root):
    out=root/'worker-modules.json';mods={}
    for key in NAMES:
        m=sys.modules.get(key)
        if m is None:mods[key]=None;continue
        f=Path(m.__file__).resolve();mods[key]=dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    if mods[NAMES[0]] is None or mods[NAMES[1]] is None:raise ValueError('eager target model modules were not loaded')
    out.write_text(json.dumps(mods,indent=2));return mods

def experts(config):
    root=Path(config['root']);seen=set()
    def hook(layer,args,out):
        if not hasattr(layer,'w13_scheme') or layer.layer_id in seen:return
        seen.add(layer.layer_id);record={}
        for name in ('w13_weight','w13_weight_scale','w13_weight_offset','w2_weight','w2_weight_scale','w2_weight_offset'):
            t=getattr(layer,name);record[name]=dict(shape=list(t.shape),bytes=t.untyped_storage().nbytes(),fmt=torch_npu.get_npu_format(t))
        with (root/'expert-storage.jsonl').open('a') as f:f.write(json.dumps(dict(layer=layer.layer_id,fields=record))+'\n')
    return hook

def pools(config):
    root=Path(config['root']);captured=False;armed=False
    def hook(module,args,out):
        nonlocal captured,armed
        if not captured:
            from sglang.srt.model_executor.forward_context import get_token_to_kv_pool,get_req_to_token_pool
            kv=get_token_to_kv_pool();req=get_req_to_token_pool();full=getattr(kv,'full_kv_pool',kv);mp=req.mamba_pool;state=mp.mamba_cache
            rows=[]; owners={}; shared={}
            def visit(kind,name,obj):
                if obj is None:return
                if isinstance(obj,(list,tuple)):
                    for i,t in enumerate(obj):visit(kind,f'{name}.{i}',t)
                    return
                if not isinstance(obj,torch.Tensor) or obj.device.type!='npu':raise ValueError((kind,name,type(obj)))
                storage=obj.untyped_storage();key=(str(obj.device),storage.data_ptr());size=storage.nbytes()
                if key not in owners:owners[key]=(kind,len(owners),size)
                prior,number,nbytes=owners[key]
                if prior!=kind or nbytes!=size:raise ValueError('unclassified shared storage')
                rows.append(dict(kind=kind,name=name,shape=list(obj.shape),stride=list(obj.stride()),dtype=str(obj.dtype),offset=obj.storage_offset(),fmt=torch_npu.get_npu_format(obj),storage_number=number,storage_bytes=size))
            for name in ['k_buffer','v_buffer']:visit('kv',name,getattr(full,name))
            for f in fields(state):visit('gdn',f.name,getattr(state,f.name))
            sums={kind:sum(n for cat,_,n in owners.values() if kind==cat) for kind in ['kv','gdn']};assert all(sums.values())
            record=dict(pool_class=type(full).__name__,page_size=full.page_size,kv_capacity=full.size,gdn_capacity=mp.size,physical_bytes=sums,fields=rows)
            (root/'pool-storage.json').write_text(json.dumps(record,indent=2)); captured=True
        if (root/'memory-window').exists() and not (root/'worker-modules.json').exists():
            save(root)
        if (root/'memory-window').exists():
            if not armed:torch.npu.reset_peak_memory_stats();armed=True
            with (root/'allocator-window.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=time.time(),allocated=torch.npu.memory_allocated(),reserved=torch.npu.memory_reserved(),peak_allocated=torch.npu.max_memory_allocated(),peak_reserved=torch.npu.max_memory_reserved()))+'\n')
        else:armed=False
    return hook
