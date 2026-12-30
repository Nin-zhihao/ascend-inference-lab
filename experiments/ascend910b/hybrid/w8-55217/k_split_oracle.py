"""Factor CPU arithmetic from split weighted combination using one frozen layer/input."""
import json,sys
from pathlib import Path
import torch,torch_npu
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor
from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_cpu_layer import native
import paged_experts_npu as paging
ROOT=Path('/probe');FIELDS=('w13_weight','w13_weight_scale','w13_weight_offset','w2_weight','w2_weight_scale','w2_weight_offset')
def fields(lid):
    d=next(json.loads(i)['fields'] for i in (ROOT/'b0-eager-w8-statefix.vxbUdO/experts-228.jsonl').read_text().splitlines() if json.loads(i)['layer']==lid);result=[]
    for name in FIELDS:
        s=d[name];dt=getattr(torch,s['dtype'][6:]);shape=tuple(s['shape']);width=s['storage_bytes']//256
        f=paging.npu_alloc_opaque_slot_table(shape,dt,torch.device('npu:0'),29) if s['format']==29 else torch.empty(shape,dtype=dt,device='npu')
        host=torch.from_file('/store/'+str(lid)+'-'+name+'.nzrow',size=s['storage_bytes'],dtype=torch.uint8).reshape(256,width)
        for i in range(0,256,2):paging.npu_copy_storage_h2d(f,host[i:i+2].pin_memory(),num_rows=2,slot_offset=i)
        result.append(f)
    return result
def diff(a,b):
    a,b=a.float(),b.float();assert torch.isfinite(a).all() and torch.isfinite(b).all();z=(a-b).abs();return dict(max_abs=z.max().item(),unequal=int((z>0).sum()),count=z.numel(),outside=int((z>.01+.01*b.abs()).sum()))
def main():
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True;cpu=CpuInt8Executor('/model');rank=json.loads((ROOT/'causal-cold-routes.json').read_text())['rankings'];base=ROOT/'route-fixtures-base.aybRML';out=Path(sys.argv[1])
    with out.open('x') as stream:
        for lid in (0,10,20,30,39):
            f=fields(lid)
            for c in (8,16):
                t=torch.load(base/f'heldout-c{c}.l{lid:02}.s001.pt',weights_only=True);x,ids,w=[t[k].npu() for k in ('x','ids','weights')];ids=ids.int();hot=set(rank[str(lid)][:128]);cold=sorted(set(ids.cpu().flatten().tolist())-hot);mask=torch.isin(ids.cpu(),torch.tensor(cold,dtype=torch.int32)).npu()
                ref=native(x,ids,w,f);assert torch.equal(ref.cpu(),t['output']);nr=ids.numel();rx=x.repeat_interleave(ids.shape[1],dim=0);ri=ids.view(nr,1);ones=torch.ones_like(ri,dtype=x.dtype)
                yr=native(rx,ri,ones,f).reshape(*ids.shape,-1);cp=cpu.run(lid,t['x'],t['ids'],cold).npu()
                hotout=native(x,ids.masked_fill(mask,0),w.masked_fill(mask,0),f)
                def split(cold_rows):return (hotout.float()+(cold_rows.float()*w[:,:,None].float()).sum(1)).to(x.dtype)
                n=yr.masked_fill(~mask[:,:,None],0);mixed=torch.where(mask[:,:,None],cp.bfloat16(),yr)
                # Controlled oracle: each original route already has its output;
                # use the native finalizer with a simple per-token identity table.
                ix=torch.arange(nr,device=x.device,dtype=torch.int32)
                def joint(routes):return torch.ops.npu.npu_moe_finalize_routing(routes.reshape(nr,-1).contiguous(),skip1=None,skip2=None,bias=None,scales=w.to(x.dtype),expanded_src_to_dst_row=ix,export_for_source_row=ids,drop_pad_mode=2)
                o=joint(yr);record=dict(layer=lid,c=c,cold_entries=mask.sum().item(),all_native_joint=diff(o,ref),native_split=diff(split(n),ref),cpu_cold_rows=diff(cp[mask],yr[mask]),cpu_split=diff(split(cp),ref),cpu_joint=diff(joint(mixed),ref));stream.write(json.dumps(record)+'\n');stream.flush()
            del f;torch.npu.empty_cache()
    cpu.pool.shutdown()
if __name__=='__main__':main()
