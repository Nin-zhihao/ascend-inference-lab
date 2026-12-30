"""Use identical resident inputs and routes to isolate CPU arithmetic and execution order."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from k_split_oracle import fields, diff, ROOT
from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_cpu_layer import W8CpuLayer, native, native_hot_rows, finish_joint
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor
from concurrent.futures import ThreadPoolExecutor


def hot_slots(full, hot):
    result = []
    idx = torch.tensor(hot, device='npu', dtype=torch.long)
    for t in full:
        fmt = torch_npu.get_npu_format(t)
        linear = torch_npu.npu_format_cast(t,2) if fmt == 29 else t
        selected = linear.index_select(0,idx).contiguous()
        result.append(torch_npu.npu_format_cast(selected,29) if fmt == 29 else selected)
    return result


def joint_rows(x, ids, weights, full):
    n = ids.numel()
    ids1 = ids.reshape(n,1)
    y = native(x.repeat_interleave(ids.shape[1],0),ids1,torch.ones_like(ids1,dtype=x.dtype),full)
    return torch.ops.npu.npu_moe_finalize_routing(y,skip1=None,skip2=None,bias=None,scales=weights.to(x.dtype),expanded_src_to_dst_row=torch.arange(n,dtype=torch.int32,device=x.device),export_for_source_row=ids,drop_pad_mode=2)


def replay(cid, fixture, full, ranks, executor, pool):
    x, ids, weights, expected = [fixture[k].npu() for k in ('x','ids','weights','output')]
    ids = ids.int()
    assert x.shape==(1024,2048) and ids.shape==weights.shape==(1024,8)
    direct = native(x,ids,weights,full)
    native_diff = diff(direct,expected)
    obj = W8CpuLayer.__new__(W8CpuLayer)
    hot = ranks[str(cid)][:128]
    obj.hot, obj.layer, obj.calls, obj.cpu, obj.dispatch = set(hot), cid, 0, executor, pool
    obj.table = torch.tensor([hot.index(e) if e in obj.hot else -1 for e in range(256)],dtype=torch.int32,device=x.device)
    obj.fields = hot_slots(full,hot)
    split, per_route, mixed_npu = [], [], []
    for start in range(0,len(x),32):
        xx, ii, ww = [v[start:start+32] for v in (x,ids,weights)]
        mask = obj.table[ii.long()]<0
        positions = torch.where(mask.flatten())[0]
        cold = torch.zeros((ii.numel(),x.shape[1]),device=x.device,dtype=x.dtype)
        if positions.numel():
            ci = ii.flatten()[positions,None]
            projected = native(xx[positions//ii.shape[1]],ci,torch.ones_like(ci,dtype=x.dtype),full)
            cold.index_copy_(0,positions,projected)
        hh = native_hot_rows(xx,obj.table[ii.long()],obj.fields)
        mixed_npu.append(finish_joint(hh,(mask,cold),ii,ww,xx))
        split.append(native(xx,ii,ww,full)); per_route.append(joint_rows(xx,ii,ww,full))
    chunked, routed = torch.cat(split), torch.cat(per_route)
    actual = obj(x, SimpleNamespace(topk_ids=ids,topk_weights=weights))
    return dict(layer=cid,shape=list(x.shape),cold_routes=int((obj.table[ids.long()]<0).sum()),
                whole_native_vs_service=native_diff, chunked_vs_whole=diff(chunked,direct),
                native_per_route_vs_chunked=diff(routed,chunked),
                hot_remap_and_partition_vs_native_per_route=diff(torch.cat(mixed_npu),routed), cpu_vs_same_native_partition=diff(actual,torch.cat(mixed_npu)),packaged_joint_vs_service=diff(actual,expected))


def main():
    root, dest = map(Path,sys.argv[1:])
    seal = json.loads((root/'fixture-sha.json').read_text())['files']
    torch.set_num_threads(1);torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
    ranks=json.loads((ROOT/'causal-cold-routes.json').read_text())['rankings']
    cpu=CpuInt8Executor('/model')
    try:
        with ThreadPoolExecutor(1) as pool, dest.open('x') as out:
            for i in (0,10,20,30,39):
                f=root/f'prefill-l{i:02}.pt'
                assert hashlib.sha256(f.read_bytes()).hexdigest()==seal[f.name]
                record=replay(i,torch.load(f,weights_only=True),fields(i),ranks,cpu,pool)
                out.write(json.dumps(record)+'\n');out.flush()
    finally:
        cpu.pool.shutdown()


if __name__=='__main__':
    main()
