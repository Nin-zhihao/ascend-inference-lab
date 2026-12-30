"""Cold-route projection error against routed quantization, on sealed real fixtures."""
import hashlib,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch,torch_npu
from k_router_quant_table import route
from staged_w8 import npu_project
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor,quant


def main(root,dest):
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    rank=json.loads(Path('/probe/causal-cold-routes.json').read_bytes())['rankings'];seal=json.loads((root/'fixture-sha.json').read_bytes())['files'];cpu=CpuInt8Executor('/model')
    try:
        with dest.open('x') as out:
            for lid in (0,10,20,30,39):
                file=root/f'prefill-l{lid:02}.pt';assert hashlib.sha256(file.read_bytes()).hexdigest()==seal[file.name];f=torch.load(file,weights_only=True);x,ids=f['x'],f['ids'];cold=set(rank[str(lid)][128:]);old,olds=quant(x);new,news=cpu.input_quant(x);routed,rs=route(x,ids);processed=0
                stats=defaultdict(lambda:dict(n=0,different=0,over_tolerance=0,max_abs=0.,squared_error=0.,reference_energy=0.))
                def cmp(name,a,b):
                    assert a.shape==b.shape;d=(a.double()-b.double()).abs();assert torch.isfinite(d).all();v=stats[name];v['n']+=d.numel();v['different']+=int((a!=b).sum());v['over_tolerance']+=int((d>.01+.01*b.double().abs()).sum());v['max_abs']=max(v['max_abs'],d.max().item());v['squared_error']+=(d*d).sum().item();v['reference_energy']+=b.double().square().sum().item()
                for e in sorted(cold):
                    row,col=torch.where(ids==e)
                    if not len(row):continue
                    processed+=len(row);gate,down=cpu.get(lid,e)
                    def proj(q,s,p):return npu_project(q.npu(),s.npu(),p[0],p[2]).cpu()
                    ng=proj(routed[row],rs[row],gate);na,ns=torch_npu.npu_dequant_swiglu_quant(ng.npu(),quant_mode=1,activate_left=True);na,ns=na.cpu(),ns.cpu();ny=proj(na,ns,down)
                    # Fix both inputs for each diagnostic. Never use an independently
                    # quantized activation as the native router reference.
                    for label,q0,sc0,pair,gold in [('gate',routed[row],rs[row],gate,ng),('down',na,ns,down,ny)]:
                        w,sums,ws=pair;inp=q0.contiguous().numpy();acc=np.empty((len(inp),len(w)),dtype=np.int32)
                        assert cpu.fn(inp.ctypes.data,w.ctypes.data,sums.ctypes.data,acc.ctypes.data,w.shape[1],len(w),len(inp))==0
                        af=torch.from_numpy(acc).float();t=sc0[:,None];ws=ws.float()
                        for op,res in [('token_first',af*t*ws),('weight_first',af*ws*t),('scales_first',af*(t*ws))]:cmp(label+'_'+op,res.bfloat16(),gold)
                    gu,up=ng.float().chunk(2,-1)
                    for fn,activated in [('silu',torch.nn.functional.silu(gu)*up),('exp',gu/(1+torch.exp(-gu))*up)]:
                        peak=activated.abs().amax(-1);den=torch.where(peak==0,1.,peak)
                        for scale_kind,scale in [('divide',peak/127.),('multiply',peak*(1./127.)),('inverse_gain',torch.where(peak==0,0.,1./(127./den)))]:
                            cmp('swiglu_'+fn+'_'+scale_kind+'_scale',scale,ns)
                        for rule,y in [('divide',activated/torch.where(peak==0,1.,peak/127.)[:,None]),('gain',activated*(127./den)[:,None]),('reciprocal_scale',activated*(1./torch.where(peak==0,1.,peak/127.))[:,None])]:cmp('swiglu_'+fn+'_'+rule+'_int8',y.round().clamp(-128,127).to(torch.int8),na)
                    for label,q,s in [('legacy',old,olds),('corrected',new,news)]:
                        g=cpu.project(q[row],s[row],gate);gu,up=g.float().chunk(2,-1);aq,asc=quant(torch.nn.functional.silu(gu)*up);y=cpu.project(aq,asc,down)
                        cmp(label+'_gate',g,ng);cmp(label+'_activation',aq,na);cmp(label+'_output',y,ny)
                    cmp('cpu_down_given_native_activation',cpu.project(na,ns,down),ny)
                assert processed==sum(int((ids==e).sum()) for e in cold)
                out.write(json.dumps(dict(layer=lid,cold_routes=processed,router_int8_differences=int((new!=routed).sum()),router_scale_differences=int((news!=rs).sum()),stages=stats))+'\n');out.flush()
    finally:cpu.pool.shutdown()

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
