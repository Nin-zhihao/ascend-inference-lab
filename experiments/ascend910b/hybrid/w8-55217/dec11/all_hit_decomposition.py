"""Factor the measured C16 all-hit overhead at fixed route IDs, slot order, and physical weights."""
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from handoff_device_probe import layer, native
from sglang.srt.hardware_backend.npu.moe import w8_paged_layer as impl


def main():
    torch.npu.set_device(0);torch.npu.config.allow_internal_format=True;torch.set_num_threads(1)
    schedule=Path('/probe/costs.rPn7yt/plan/schedule.json').read_bytes();assert hashlib.sha256(schedule).hexdigest()=='fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da'
    jobs=json.loads(schedule)['all_hit'];obj,full=layer(20);obj.keep_prefill=obj.gather_prefill=True;obj.bulk_prefill=False;obj.ring=None
    try:
        with Path('/results/decomposition.jsonl').open('x',buffering=1) as out:
            for job in jobs:
                f=Path('/probe/route-fixtures-base.aybRML')/job['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==job['fixture_sha'] and job['layer']==20
                t=torch.load(f,weights_only=True);x=t['x'].npu(); ids=t['ids'].int().npu();w=t['weights'].npu();top=SimpleNamespace(topk_ids=ids,topk_weights=w)
                ref=native(x,ids,w,full);assert torch.allclose(ref.cpu(),t['output'],rtol=.01,atol=.01)
                obj(x,top);obj(x,top);torch.npu.synchronize();assert obj.cnt.item()==0
                slots=obj.es[ids.long()].int();assert (slots>=0).all() and torch.equal(obj.se[slots.long()],ids)
                def decision_only():
                    # Only legal for the fixed, already resident fixture. The decision kernel
                    # still runs and remaps every route. Check the actual miss count every time.
                    with patch.object(impl,'compact_page_in',lambda *args,**kw: None):return obj(x,top)
                ops={'full':lambda:native(x,ids,w,full),'slots':lambda:native(x,slots,w,obj.fields),'decision_slots':decision_only,'production':lambda:obj(x,top)}
                graphs={}; ys={}; samples={a:[] for a in ops}
                for arm,fn in ops.items():
                    assert torch.equal(fn(),ref);torch.npu.synchronize();graphs[arm]=torch.npu.NPUGraph()
                    with torch.npu.graph(graphs[arm]):ys[arm]=fn()
                rng=random.Random(6942+job['rows'])
                for rep in range(110):
                    arms=list(ops);rng.shuffle(arms)
                    for arm in arms:
                        torch.npu.synchronize();a=time.perf_counter_ns();graphs[arm].replay();torch.npu.synchronize();us=(time.perf_counter_ns()-a)/1000
                        assert obj.cnt.item()==0 and torch.equal(ys[arm],ref)
                        if rep>=10:samples[arm].append(us)
                p50={arm:statistics.median(v) for arm,v in samples.items()};print(json.dumps(dict(c=job['rows'],fixture=job['fixture_sha'],p50=p50,raw_us=samples,p95={k:statistics.quantiles(v,n=100,method='inclusive')[94] for k,v in samples.items()},scope='Fixed all-resident fixture only. Slots uses offline-computed remap; decision_slots omits all six zero-length gather launches. Native math and finalizer retained. Differences include graph placement/launch effects.')),file=out)
                del graphs,ys
    finally:
        torch.npu.synchronize();obj.host.clear()
        for bank in reversed(obj.banks):bank.close()

if __name__=='__main__':main()
