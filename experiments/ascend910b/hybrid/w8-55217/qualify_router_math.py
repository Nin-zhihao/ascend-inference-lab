"""Independent exact routing checks for the packaged W8 CPU candidate."""
import hashlib,json,sys
from pathlib import Path
import torch,torch_npu
from k_router_quant_table import route
from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_router_input import router_input_quant
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import quant


def main():
    root, dest=map(Path,sys.argv[1:]);torch.npu.set_device(0);torch.set_num_threads(1);gen=torch.Generator().manual_seed(91017)
    files=json.loads((root/'fixture-sha.json').read_bytes())['files'];records=[]
    def check(label,x,ids):
        q,sc=router_input_quant(x);legacy,old_scale=quant(x);native,ns=route(x,ids)
        records.append(dict(case=label,rows=len(x),values=x.numel(),old_int8=int((legacy!=native).sum()),old_scale=int((old_scale!=ns).sum()),int8=int((q!=native).sum()),scale=int((sc!=ns).sum()),finite=bool(torch.isfinite(sc).all())))
    for lid in (0,10,20,30,39):
        p=root/f'prefill-l{lid:02}.pt';assert hashlib.sha256(p.read_bytes()).hexdigest()==files[p.name];f=torch.load(p,weights_only=True);check(f'layer{lid}',f['x'],f['ids'])
    # Vary scale exponents independently of calibration, random signs, and test
    # the complete synthetic mantissa boundary at half-peak for each row.
    for exponent in (-40,-11,0,17,40):
        mant=(1+torch.arange(128,dtype=torch.float32)/128)*(2.**exponent)
        x=((torch.rand((128,2048),generator=gen)*2-1)*mant[:,None]).bfloat16();x[:,0]=mant;x[:,1]=.5*mant;x[:,2]=-.5*mant
        ids=torch.rand((128,256),generator=gen).topk(8,dim=1).indices.int();check(f'synthetic-exp{exponent}',x,ids)
    dest.write_text(json.dumps(records,indent=2));assert all(not r['int8'] and not r['scale'] and r['finite'] for r in records)


if __name__=='__main__':main()
