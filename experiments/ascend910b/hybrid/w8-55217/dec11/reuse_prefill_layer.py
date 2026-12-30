"""Paired real prefill A/B after equal prior prefill or graph decode, plus fault recovery."""
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from handoff_device_probe import layer, native, paging
from sglang.srt.hardware_backend.npu.moe import w8_paged_layer as impl
from sglang.srt.hardware_backend.npu.moe.prefill_reuse_plan import schedule


def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    lid = 20
    root = Path('/probe/k-prefill-base.Gkm0el')
    f = root/f'prefill-l{lid:02}.pt'
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest == json.loads((root/'fixture-sha.json').read_bytes())['files'][f.name]
    t = torch.load(f, weights_only=True)
    obj, full = layer(lid)
    obj.gather_prefill = obj.keep_prefill = True
    obj.bulk_prefill = False
    obj.ring = None
    try:
        def inputs(s):
            ids = t['ids'][s].int().npu(); x = t['x'][s].npu(); w = t['weights'][s].npu()
            return x, SimpleNamespace(topk_ids=ids,topk_weights=w), native(x,ids,w,full)

        ax, at, ar = inputs(slice(0,512)); bx, bt, br = inputs(slice(512,1024)); dx, dt, dr = inputs(slice(504,512))
        ids = bt.topk_ids.cpu().flatten().tolist(); freq = Counter(ids); counts = [freq[i] for i in range(256)]
        assert len(freq)>128 and len(ax)==len(bx)==512 and len(set(at.topk_ids.cpu().flatten().tolist()))>128
        obj.reuse_prefill = False
        obj(dx,dt); torch.npu.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            de = obj(dx,dt)
        fixed = [x.data_ptr() for x in [obj.se,obj.es,obj.ages,obj.step,obj.src,obj.dst,obj.cnt,*obj.fields]]

        def prepare(graph_between):
            obj.reuse_prefill=False
            assert torch.equal(obj(ax,at),ar)
            if graph_between:
                graph.replay(); assert torch.equal(de,dr)
            return obj.se.cpu().tolist()

        def check_fields(owners):
            reverse = obj.es.cpu().tolist()
            used = [s for s,e in enumerate(owners) if e>=0]
            assert obj.se.cpu().tolist()==owners and len(set(owners[s] for s in used))==len(used)
            assert all(reverse[owners[s]]==s for s in used)
            assert all((v<0 and e not in owners) or (0<=v<len(owners) and owners[v]==e) for e,v in enumerate(reverse))
            for field,bank in zip(obj.fields,obj.host):
                buf=torch.empty((128,paging.npu_row_nbytes(field)),dtype=torch.uint8,pin_memory=True)
                paging.npu_copy_storage_d2h(buf,field)
                assert torch.equal(buf[used],bank[[owners[s] for s in used]])
            assert fixed==[v.data_ptr() for v in [obj.se,obj.es,obj.ages,obj.step,obj.src,obj.dst,obj.cnt,*obj.fields]]

        rng=random.Random(114)
        with Path('/results/result.jsonl').open('x',buffering=1) as out:
            for between in (False, True):
                raw={False:[],True:[]}; payload={}; expected_prior=prepare(between)
                for rep in range(110):
                    order=[False,True];rng.shuffle(order)
                    for reuse in order:
                        assert prepare(between)==expected_prior
                        n, waves, owners=schedule(expected_prior if reuse else [-1]*128, counts,128)
                        obj.reuse_prefill=reuse;torch.npu.synchronize();start=time.perf_counter_ns()
                        y=obj(bx,bt);torch.npu.synchronize();us=(time.perf_counter_ns()-start)/1000
                        assert torch.equal(y,br)
                        if rep>=10:raw[reuse].append(us)
                        if rep in (0,109):
                            check_fields(owners);graph.replay();assert torch.equal(de,dr)
                            # Audit the production gather count outside the timed replay.
                            prepare(between);obj.reuse_prefill=reuse;seen=[];real=impl.compact_page_in
                            def checked(*args,**kwargs):
                                seen.append(args[5].item());return real(*args,**kwargs)
                            with patch.object(impl,'compact_page_in',checked):
                                assert torch.equal(obj(bx,bt),br)
                            assert sum(seen)==n
                            payload[reuse]=dict(loaded=n,bytes=n*3164160,wave_order=[v[0] for v in waves])
                print(json.dumps(dict(fixture_sha=digest,between_decode=between,unique=len(freq),payload=payload,
                      p50_us={k:statistics.median(v) for k,v in raw.items()},p95_us={k:float(np.percentile(v,95)) for k,v in raw.items()},raw_us=raw)),file=out)
        prior=prepare(True);obj.reuse_prefill=True
        class Interrupted(Exception):pass
        partial=[]
        def interrupted(hosts,slots,widths,src,dst,count,*,layout):
            n=count.item(); ee=src[:n].cpu().tolist(); vv=dst[:n].cpu().tolist()
            for field,bank in zip(obj.fields[:3],obj.host[:3]):
                for e,v in zip(ee,vv):
                    paging.npu_copy_storage_h2d(field,bank[e:e+1],slot_offset=v,non_blocking=True)
            torch.npu.synchronize();partial.append(n);raise Interrupted()
        with patch.object(impl,'compact_page_in',interrupted):
            try:obj(bx,bt)
            except Interrupted:pass
            else:raise AssertionError('missing injected failure')
        assert len(partial)==1 and partial[0]>0 and all(e==-1 for e in obj.se.cpu().tolist()) and all(v==-1 for v in obj.es.cpu().tolist())
        graph.replay(); assert torch.equal(de,dr) and obj.cnt.item()==len(set(dt.topk_ids.flatten().tolist()))
        check_fields(obj.se.cpu().tolist())
        assert torch.equal(obj(bx,bt),br)
        Path('/results/recovery.json').write_text(json.dumps(dict(failed_fields=3,affected_rows=partial[0],fresh_graph_reload=True,prefill_recovered=True)))
    finally:
        torch.npu.synchronize();obj.host.clear()
        for bank in reversed(obj.banks):bank.close()


if __name__=='__main__':main()
