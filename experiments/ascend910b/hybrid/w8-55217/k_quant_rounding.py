"""Compare rounding and scale evaluation on real activations against NPU quantization."""
import json,sys
from pathlib import Path
import torch,torch_npu


def main():
    root,out=map(Path,sys.argv[1:]);torch.npu.set_device(0);torch.set_num_threads(1)
    with out.open('x') as stream:
        for lid in (0,10,20,30,39):
            x=torch.load(root/f'prefill-l{lid:02}.pt',weights_only=True)['x'];q,s=torch_npu.npu_dynamic_quant(x.npu());q,s=q.cpu(),s.cpu();x=x.float();mx=x.abs().amax(-1);assert (mx>0).all()
            rec={};scales={'div127':mx/127.,'mul_inv127':mx*(1./127.)}
            ns=s[:,None];candidates={'native_scale_div':x/ns,'native_scale_mul_recip':x*ns.reciprocal(), 'divmax_mul127':(x/mx[:,None])*127.,'mul_127_divmax':x*(127./mx[:,None]),'mul127_divmax':(x*127.)/mx[:,None], 'mul_recipmax_127':x*(mx.reciprocal()*127.)[:,None]}
            for k,sc in scales.items():
                candidates[k+'_div']=x/sc[:,None];candidates[k+'_mul_recip']=x*sc.reciprocal()[:,None]
            for k,y in candidates.items():
                for name,r in [('ties_even',y.round()),('ties_away',torch.sign(y)*(y.abs()+.5).floor())]:
                    actual=r.clamp(-128,127).to(torch.int8);rec[k+'/'+name]=int((actual!=q).sum())
            stream.write(json.dumps(dict(layer=lid,rows=len(x),values=x.numel(),scale_errors={k:int((v!=s).sum()) for k,v in scales.items()},quant_errors=rec))+'\n');stream.flush()


if __name__=='__main__':main()
