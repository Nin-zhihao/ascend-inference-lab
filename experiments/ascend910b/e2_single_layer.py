"""Read one real layer, run native W8A8 postprocessing and audit exact NZ slices."""
import contextlib
import hashlib
import json
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from safetensors import safe_open

from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic as native
from vllm_ascend.quantization.quant_type import QuantType

ROOT=pathlib.Path('/models/35b')
KEY_PREFIX='model.language_model.layers.0.mlp.experts.'
PARAMS=('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale',
        'w13_weight_offset','w2_weight_offset','w13_weight_scale_fp32')


def scheme():
    # Constructor only supplies distributed MC2 metadata. E2 exercises the
    # native local scheme with the flags observed in the single-card baseline.
    method=object.__new__(native.AscendW8A8DynamicFusedMoEMethod)
    method.use_expert_weight_list=False
    method.quant_type=QuantType.W8A8
    return method


def preprocess(method, weights):
    layer=torch.nn.Module()
    for name,value in weights.items():
        setattr(layer,name,torch.nn.Parameter(value.npu(),requires_grad=False))
    with patch.object(native,'get_ascend_config',return_value=SimpleNamespace(enable_fused_mc2=0)), \
         patch.object(native,'get_current_vllm_config',return_value=None), \
         patch.object(native,'use_cann_megamoe',return_value=False):
        method.process_weights_after_loading(layer)
    torch.npu.synchronize()
    return layer


def open_experts(stack, ids):
    index=json.loads((ROOT/'quant_model_weights.safetensors.index.json').read_bytes())['weight_map']
    sources={}
    method=scheme()
    data=method.get_weight(len(ids),512,2048,torch.bfloat16)
    data.update(method.get_dynamic_quant_param(len(ids),512,2048,torch.bfloat16))
    for slot,expert in enumerate(ids):
        for attr in ('weight','weight_scale','weight_offset'):
            for proj,dst in (('gate_proj',data['w13_'+attr][slot,:512]),('up_proj',data['w13_'+attr][slot,512:]),('down_proj',data['w2_'+attr][slot])):
                key=f'{KEY_PREFIX}{expert}.{proj}.{attr}'
                shard=index[key]
                if shard not in sources:
                    sources[shard]=stack.enter_context(safe_open(str(ROOT/shard),framework='pt',device='cpu'))
                value=sources[shard].get_tensor(key)
                assert value.shape==dst.shape
                dst.copy_(value)
    return method,data


def raw_cpu(value):
    # Neither Tensor.cpu() nor UntypedStorage.copy_ is a portable physical-NZ
    # byte reader in TorchNPU. Use an explicit device-to-host ACL copy.
    import acl

    src=value.untyped_storage()
    result=torch.empty(src.nbytes(),dtype=torch.uint8)
    torch.npu.synchronize()
    ret=acl.rt.memcpy(result.data_ptr(),src.nbytes(),src.data_ptr(),src.nbytes(),2)
    assert ret==0,ret
    return result


def describe(tensor):
    logical=tensor.numel()*tensor.element_size()
    storage=tensor.untyped_storage().nbytes()
    return {'shape':list(tensor.shape),'stride':list(tensor.stride()),'dtype':str(tensor.dtype),
            'format':int(torch_npu.get_npu_format(tensor)), 'logical_bytes':logical,
            'storage_bytes':storage,'padding_bytes':storage-logical,'offset':tensor.storage_offset(),
            'physical_shape':getattr(torch_npu,'get_storage_size',lambda value:None)(tensor)}


def main():
    path=pathlib.Path(sys.argv[1])
    assert not path.exists()
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    chosen=[0,7,51,100,128,200,237,255]
    stats={}
    with contextlib.ExitStack() as stack:
        method,full_cpu=open_experts(stack,list(range(256)))
    full=preprocess(method,full_cpu)
    multi=preprocess(method,{name:val[chosen] for name,val in full_cpu.items()})
    for slot,expert in enumerate(chosen):
        one=preprocess(method,{name:val[expert:expert+1].clone() for name,val in full_cpu.items()})
        for name in PARAMS:
            full_weight=getattr(full,name)
            multi_weight=getattr(multi,name)
            one_weight=getattr(one,name)
            if name.endswith('_weight'):
                assert int(torch_npu.get_npu_format(full_weight))==29
                assert int(torch_npu.get_npu_format(multi_weight))==29
                assert int(torch_npu.get_npu_format(one_weight))==29
            n=one_weight.untyped_storage().nbytes()
            assert full_weight.untyped_storage().nbytes()==256*n
            assert multi_weight.untyped_storage().nbytes()==len(chosen)*n
            expected=raw_cpu(one_weight)
            # Do not use a logical Tensor slice on NZ. Read only the raw byte region.
            for packed,index in [(full_weight,expert),(multi_weight,slot)]:
                # Ascend storage slices are not a portable byte-copy source.
                # Copy the complete physical storage once, then compare the
                # exact expert byte range on CPU; this preserves NZ padding.
                packed_raw=raw_cpu(packed)
                observed=packed_raw[index*n:(index+1)*n]
                if not torch.equal(observed,expected):
                    cpu_packed=raw_cpu(packed)
                    logical=packed.cpu()[index:index+1]
                    single_logical=one_weight.cpu()
                    diagnostic={'name':name,'expert':expert,'slot':index,'packed':describe(packed),'one':describe(one_weight),
                                'storage_slice_equal':False,'full_raw_then_cpu_slice_equal':torch.equal(cpu_packed[index*n:(index+1)*n],expected),
                                'logical_equal':torch.equal(logical,single_logical),'raw_mismatch_count':int((cpu_packed[index*n:(index+1)*n]!=expected).sum()),
                                'first_full_bytes':cpu_packed[:64].tolist(),'first_single_bytes':expected[:64].tolist()}
                    (path.parent/'e2-layout-diagnostic.json').write_text(json.dumps(diagnostic,indent=2))
                    raise AssertionError(diagnostic)
            record=stats.setdefault(name,{'full':describe(full_weight),'multi':describe(multi_weight),'single':describe(one_weight),'expert_sha256':{}})
            record['expert_sha256'][expert]=hashlib.sha256(expected.numpy().tobytes()).hexdigest()
    result={'passed':True,'device':torch.npu.get_device_name(0),'source_layer':0,
            'expert_ids':chosen,'fields':stats,'weights_single_multi_full_byte_exact':True,
            'native_process_weights_after_loading':True,'checkpoint_closed_before_postprocess':True}
    path.write_text(json.dumps(result,indent=2))
    print(json.dumps({'passed':True,'fields':list(stats),'experts':chosen}))


if __name__=='__main__':
    main()
