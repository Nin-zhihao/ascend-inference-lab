"""在原版 v0.30 镜像中验证 arch22 的实际算子、pinned DMA 和 stream/event。"""
import datetime
import json
import pathlib
import traceback

import torch
import torch_npu

OUT=pathlib.Path('/experiment/evidence/e0-smoke.json')
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stages':{}}


def stage(name, fn):
    value=fn()
    torch.npu.synchronize()
    result['stages'][name]={'passed':True,'details':value}
    OUT.write_text(json.dumps(result,indent=2))
    print(name,value,flush=True)


def init():
    torch.manual_seed(42)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    return {'device':torch.npu.get_device_name(0),'count':torch.npu.device_count()}


def float_mm():
    x=torch.arange(64*64,dtype=torch.float32).reshape(64,64).remainder(5)
    w=torch.eye(64,dtype=torch.float32)
    y=x.npu()@w.npu()
    assert torch.equal(y.cpu(),x)
    return {'bitwise_equal':True}


def int8_mm():
    x=torch.randint(-3,4,(16,64),dtype=torch.int8)
    w=torch.randint(-3,4,(64,32),dtype=torch.int8)
    scale=torch.ones(32,dtype=torch.float32).npu()
    y=torch_npu.npu_quant_matmul(x.npu(),w.npu(),scale,output_dtype=torch.float16)
    ref=(x.float()@w.float()).half()
    torch.testing.assert_close(y.cpu(),ref,rtol=0,atol=0)
    return {'bitwise_equal':True,'shape':list(y.shape)}


def int8_gmm():
    xs=[torch.randint(-3,4,(8,64),dtype=torch.int8) for _ in range(2)]
    ws=[torch.randint(-3,4,(64,32),dtype=torch.int8) for _ in range(2)]
    weights=torch_npu.npu_format_cast(torch.stack(ws).npu(),29)
    assert int(torch_npu.get_npu_format(weights)) == 29, 'expected FRACTAL_NZ'
    groups=torch.tensor([8,8],dtype=torch.int64).npu()
    outputs=torch_npu.npu_grouped_matmul([torch.cat(xs).npu()],[weights],scale=[torch.ones((2,32),dtype=torch.float32).npu()],per_token_scale=[torch.ones(16,dtype=torch.float32).npu()],split_item=2,group_type=0,group_list=groups,group_list_type=1,output_dtype=torch.float16)
    expected=torch.cat([(x.float()@w.float()).half() for x,w in zip(xs,ws)])
    torch.testing.assert_close(outputs[0].cpu(),expected,rtol=0,atol=0)
    return {'groups':2,'bitwise_equal':True,'weight_format':torch_npu.get_npu_format(weights)}


def dma_events():
    src=torch.arange(1024*1024,dtype=torch.int32).to(torch.uint8).pin_memory()
    dst=torch.empty_like(src,device='npu')
    back=torch.empty_like(src,pin_memory=True)
    copy=torch.npu.Stream()
    compute=torch.npu.Stream()
    with torch.npu.stream(copy):
        dst.copy_(src,non_blocking=True)
        ready=copy.record_event()
    with torch.npu.stream(compute):
        compute.wait_event(ready)
        back.copy_(dst,non_blocking=True)
        done=compute.record_event()
    done.synchronize()
    assert torch.equal(src,back)
    return {'bytes':src.numel(),'pinned':src.is_pinned(),'bitwise_equal':True,'two_streams':True}


try:
    for name,fn in [('device_init',init),('fp32_matmul',float_mm),('int8_quant_matmul',int8_mm),('int8_grouped_matmul',int8_gmm),('pinned_dma_events',dma_events)]:
        result['active_stage']=name
        stage(name,fn)
    result['passed']=True
except Exception:
    result['passed']=False
    result['error']=traceback.format_exc()
    raise
finally:
    OUT.write_text(json.dumps(result,indent=2))
