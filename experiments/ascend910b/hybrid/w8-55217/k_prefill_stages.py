"""Localize cold-route differences by swapping one original W8 projection stage at a time."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import torch,torch_npu
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor, quant
from staged_w8 import npu_project


def main():
    root,dest=map(Path,sys.argv[1:]);seal=json.loads((root/'fixture-sha.json').read_text())['files'];rank=json.loads(Path('/probe/causal-cold-routes.json').read_bytes())['rankings']
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    cpu=CpuInt8Executor('/model')
    try:
        with dest.open('x') as out:
            for lid in (0,10,20,30,39):
                file=root/f'prefill-l{lid:02}.pt';assert hashlib.sha256(file.read_bytes()).hexdigest()==seal[file.name];f=torch.load(file,weights_only=True);x,ids=f['x'],f['ids'];cold=set(rank[str(lid)][128:]);stats=defaultdict(lambda:dict(n=0,different=0,max_abs=0.))
                def cmp(name,a,b):
                    a,b=a.cpu(),b.cpu();d=(a.float()-b.float()).abs();assert torch.isfinite(d).all();s=stats[name];s['n']+=d.numel();s['different']+=int((a!=b).sum());s['max_abs']=max(s['max_abs'],d.max().item())
                q,sc=quant(x); dr,ds=torch_npu.npu_dynamic_quant(x.npu());dr,ds=dr.cpu(),ds.cpu();cmp('input_int8',q,dr);cmp('input_scale',sc,ds)
                processed=0
                for e in sorted(cold):
                    row,col=torch.where(ids==e)
                    if not len(row):continue
                    processed+=len(row);gate,down=cpu.get(lid,e)
                    def proj(q,s,p):return npu_project(q.npu(),s.npu(),p[0],p[2]).cpu()
                    ng=proj(dr[row],ds[row],gate);cg=cpu.project(q[row],sc[row],gate)
                    cmp('gate_native_inputs',cpu.project(dr[row],ds[row],gate),ng);cmp('gate_accumulated',cg,ng)
                    na,ns=torch_npu.npu_dequant_swiglu_quant(ng.npu(),quant_mode=1,activate_left=True);na,ns=na.cpu(),ns.cpu()
                    def activate(g):
                        gate,up=g.float().chunk(2,-1);return quant(torch.nn.functional.silu(gate)*up)
                    control_a,control_s=activate(ng);cmp('swiglu_int8_native_gate',control_a,na);cmp('swiglu_scale_native_gate',control_s,ns)
                    ca,cs=activate(cg);ny=proj(na,ns,down);cy=cpu.project(ca,cs,down);cmp('down_native_inputs',cpu.project(na,ns,down),ny);cmp('down_cpu_full_chain',cy,ny)
                    # Projection B on exactly the same host inputs. Distinguish the
                    # error of arithmetic from that of upstream quantized activations.
                    cmp('down_native_with_cpu_activations',proj(ca,cs,down),ny)
                assert processed==sum(int((ids==e).sum()) for e in cold)
                out.write(json.dumps(dict(layer=lid,cold_routes=processed,stages=stats))+'\n');out.flush()
    finally:cpu.pool.shutdown()


if __name__=='__main__':main()
