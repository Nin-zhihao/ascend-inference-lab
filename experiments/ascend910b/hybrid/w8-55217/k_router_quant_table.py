"""Calibrate BF16 mantissa pairs independently of model inputs, then test the actual MoE router."""
import hashlib,json,sys
from pathlib import Path
import torch,torch_npu


def route(x, ids):
    exp=256
    q, idx, counts, scales=torch.ops.npu.npu_moe_init_routing_v2(x.npu(),ids.int().npu(),active_num=ids.numel(),expert_num=exp,expert_tokens_num_type=1,expert_tokens_num_flag=True,active_expert_range=[0,exp],quant_mode=1)
    order=idx.cpu().long(); assert torch.equal(order.sort().values,torch.arange(ids.numel()))
    # Native finalizer consumes source->destination. Verify on rowwise scales
    # and require identical quantization for all 8 copies of each token.
    qr=q.cpu()[order].reshape(*ids.shape,x.shape[-1]);sr=scales.cpu().flatten()[order].reshape_as(ids)
    assert torch.equal(qr,qr[:,0:1].expand_as(qr)) and torch.equal(sr,sr[:,0:1].expand_as(sr))
    return qr[:,0].contiguous(), sr[:,0].contiguous()


def make_table():
    # A model-independent Cartesian grid of two signs, 128 mantissas and 9
    # relative exponents. Larger exponent gaps round to zero for normal maxima.
    cols=torch.arange(9*128);mant=cols%128;delta=cols//128
    maximum=(1+torch.arange(128,dtype=torch.float32)/128)[:,None]
    values=torch.ldexp(1+mant.float()/128,-delta).expand(128,-1).minimum(maximum)
    values=torch.cat((values,-values));peaks=maximum.repeat(2,1)
    x=torch.zeros(256,2048,dtype=torch.bfloat16);x[:,:len(cols)]=values;x[:,-1:]=peaks
    ids=torch.zeros(256,1,dtype=torch.int32);q,_=route(x,ids)
    return q[:,:len(cols)].reshape(2,128,9,128).contiguous()


def quant_cpu(x,table):
    assert x.dtype==torch.bfloat16
    raw=x.contiguous().view(torch.int16).int()&65535; mag=raw&32767; mx=mag.amax(-1,keepdim=True);exp=mx>>7
    # Only normal maxima in the safe FP32 multiplier range are claimed.
    assert ((exp>=10)&(exp<=244)).all()
    gap=exp-(mag>>7);q=table[raw>>15,(mx&127).long(),gap.clamp(0,8).long(),(mag&127).long()];q=q.masked_fill((gap>8)|(mag==0),0)
    return q,x.abs().float().amax(-1)*(1./127.)


def main():
    root,out=map(Path,sys.argv[1:]);torch.npu.set_device(0);torch.set_num_threads(1);table=make_table();model_seal=json.loads((root/'fixture-sha.json').read_bytes())['files'];raw=table.numpy().tobytes();(out/'quant-table.i8').write_bytes(raw);sha=hashlib.sha256(raw).hexdigest()
    with (out/'layers.jsonl').open('x') as stream:
        for lid in (0,10,20,30,39):
            f=root/f'prefill-l{lid:02}.pt';assert hashlib.sha256(f.read_bytes()).hexdigest()==model_seal[f.name];t=torch.load(f,weights_only=True);x=t['x'];ids=t['ids'];q,sc=quant_cpu(x,table);dq,ds=torch_npu.npu_dynamic_quant(x.npu());dq,ds=dq.cpu(),ds.cpu()
            for size in (1,8,16,32,1024):
                ry,rs=route(x[:size],ids[:size]);y,s=q[:size],sc[:size];legacy_scale=x[:size].float().abs().amax(-1)/127.;legacy=(x[:size].float()/legacy_scale[:,None]).round().clamp(-128,127).to(torch.int8)
                stream.write(json.dumps(dict(layer=lid,rows=size,values=y.numel(),table_sha=sha,legacy_vs_router=int((legacy!=ry).sum()),lut_vs_router=int((y!=ry).sum()),lut_scale_vs_router=int((s!=rs).sum()),standalone_vs_router=int((dq[:size]!=ry).sum()),standalone_scale_vs_router=int((ds[:size]!=rs).sum()),lut_vs_standalone=int((y!=dq[:size]).sum())))+'\n');stream.flush()


if __name__=='__main__':main()
