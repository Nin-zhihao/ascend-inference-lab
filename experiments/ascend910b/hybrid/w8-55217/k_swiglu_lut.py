"""Recover the device's FP32 SiLU magnitude from independent BF16 probes, then validate real routed activations."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch,torch_npu
from k_router_quant_table import route
from staged_w8 import npu_project
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor

ANCHORS=(1.,1.5,1.125,1.875,1.375,1.625,1.25,1.75,1.0625,1.4375,1.8125,1.9375)
HOLDOUT=(1.0078125,1.3359375,1.9609375)

def native(g,u):
    z=torch.cat((g,u),dim=1).contiguous().npu();a,s=torch_npu.npu_dequant_swiglu_quant(z,quant_mode=1,activate_left=True);return a.cpu(),s.cpu().reshape(-1)

def measure(g,anchors):
    # Each row has a single distinct gate and constant column amplitude. Same
    # 512-wide intermediate as a real expert. Calibration never reads real inputs.
    result=[]
    for amp in anchors:
        vals=[]
        for chunk in g.split(256):
            v=chunk[:,None].expand(-1,512);_,s=native(v,torch.full_like(v,amp));vals.append(s)
        result.append(torch.cat(vals).numpy())
    return np.stack(result)

def scale(x,rule):return x/np.float32(127.) if rule=='divide' else x*np.float32(1./127.)

def solve(g,probes,rule):
    center=(probes[0]*np.float32(127.)).view(np.int32);delta=np.arange(-5,6,dtype=np.int64);bits=(center[:,None].astype('int64')+delta).clip(0,0x7f7fffff).astype('int32');values=bits.view(np.float32);mask=np.ones(bits.shape,dtype=bool)
    for amp,obs in zip(ANCHORS,probes,strict=True):mask &= scale(values*np.float32(amp),rule)==obs[:,None]
    # A unique candidate means unique among the bracketed neighboring floats,
    # not an unconditional reconstruction of the hardware's intermediate value.
    unique=mask.sum(1)==1;sel=np.abs(delta)[None,:]+(~mask)*100;idx=sel.argmin(1);answer=values[np.arange(len(g)),idx].copy();answer=np.copysign(answer,g.float().numpy());return answer,unique,mask.any(1)

def main(root,out):
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    bits=torch.arange(65536,dtype=torch.int32);bf=bits.to(torch.int16).view(torch.bfloat16);valid=torch.isfinite(bf)&(bf.float().abs()<=80)&(bf.float().abs()>=2.**-40);g=bf[valid];codes=bits[valid].numpy();probes=measure(g,ANCHORS);hold=measure(g,HOLDOUT);result={};tables={};assert np.isfinite(probes).all() and np.isfinite(hold).all()
    for rule in ('divide','multiply'):
        gain,u,fit=solve(g,probes,rule);checks=np.stack([scale(np.abs(gain)*np.float32(v),rule)==expected for v,expected in zip(HOLDOUT,hold,strict=True)]);ok=u & checks.all(0);tab=np.zeros(65536,np.float32);tab[codes]=gain;known=np.zeros(65536,bool);known[codes]=ok;known[[0,32768]]=True;tab[32768]=-0.0
        result[rule]=dict(probed=len(gain),fit=int(fit.sum()),unique=int(u.sum()),unique_and_holdout_exact=int(ok.sum()),anchors=ANCHORS,holdout=HOLDOUT);tables[rule]=(torch.from_numpy(tab),torch.from_numpy(known))
    rule=max(result,key=lambda r:result[r]['unique_and_holdout_exact']);(out/'synthetic.json').write_text(json.dumps(dict(rules=result,selected=rule),indent=2));tab,known=tables[rule];np.savez(out/'calibration.npz',lut=tab.numpy(),known=known.numpy(),scale_rule=rule)
    ranking=json.loads(Path('/probe/causal-cold-routes.json').read_bytes())['rankings'];seal=json.loads((root/'fixture-sha.json').read_bytes())['files'];cpu=CpuInt8Executor('/model');records=[]
    try:
        for lid in (0,10,20,30,39):
            p=root/f'prefill-l{lid:02}.pt';assert hashlib.sha256(p.read_bytes()).hexdigest()==seal[p.name];f=torch.load(p,weights_only=True);ids=f['ids'];q,sc=route(f['x'],ids);t=dict(layer=lid,rows=0,values=0,known_values=0,fully_known_rows=0,baseline_scale_diff=0,lut_scale_diff=0,baseline_int8_diff=0,lut_int8_diff=0,knownrow_scale_diff=0,knownrow_int8_diff=0,baseline_down_diff=0,lut_down_diff=0)
            for expert in sorted(ranking[str(lid)][128:]):
                row,_=torch.where(ids==expert)
                if not len(row):continue
                gate,down=cpu.get(lid,expert);gup=npu_project(q[row].npu(),sc[row].npu(),gate[0],gate[2]).cpu();gu,up=gup.chunk(2,-1);na,ns=native(gu,up);code=gu.contiguous().view(torch.int16).int()&65535;mask=known[code];allrow=mask.all(1);silu=torch.nn.functional.silu(gu.float());t['rows']+=len(row);t['values']+=gu.numel();t['known_values']+=int(mask.sum());t['fully_known_rows']+=int(allrow.sum());gold=cpu.project(na,ns,down)
                for name,v in [('baseline',silu),('lut',torch.where(mask,tab[code],silu))]:
                    z=v*up.float();peak=z.abs().amax(1);s=peak/127 if rule=='divide' or name=='baseline' else peak*(1./127.);a=(z*(1./torch.where(s==0,1.,s))[:,None]).round().clamp(-128,127).to(torch.int8);d=cpu.project(a,s,down);t[name+'_scale_diff']+=int((s!=ns).sum());t[name+'_int8_diff']+=int((a!=na).sum());t[name+'_down_diff']+=int((d!=gold).sum())
                    if name=='lut':t['knownrow_scale_diff']+=int((s[allrow]!=ns[allrow]).sum());t['knownrow_int8_diff']+=int((a[allrow]!=na[allrow]).sum())
            records.append(t);(out/'real.json').write_text(json.dumps(records,indent=2))
        assert sum(r['rows'] for r in records)==14523
    finally:cpu.pool.shutdown()

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
