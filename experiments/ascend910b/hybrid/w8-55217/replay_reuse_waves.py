"""Follow real route order with an explicitly simulated two-chunk prefill and native decode LRU."""
from collections import Counter
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement
from dec11.prefill_reuse_plan import schedule


def decode(initial, steps):
    owners = initial.copy()
    age = [int(e >= 0) for e in owners]
    moved = 0
    for clock, ids in enumerate(steps, start=2):
        active = set(ids)
        victims = sorted((v for v,e in enumerate(owners) if e not in active),key=lambda v:(age[v],v))
        resident = set(owners)
        cold = list(dict.fromkeys(e for e in ids if e not in resident))
        assert len(cold) <= len(victims)
        for e,v in zip(cold,victims):owners[v]=e
        for v,e in enumerate(owners):
            if e in active:age[v]=clock
        assert active <= set(owners)
        moved += len(cold)
    return moved


def replay(archive, plan, oracle):
    raw=plan.read_bytes();assert hashlib.sha256(raw).hexdigest()=='5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'
    slots=json.loads(raw)['slots']; reference=json.loads(oracle.read_bytes())['by_workload']; result={}
    with tarfile.open(archive) as tar:
        records=[json.loads(s) for s in tar.extractfile('actual-steps.jsonl').read().splitlines()]
        for key in ('tune-c8','tune-c16','heldout-c8','heldout-c16'):
            events=[r for r in records if r['batch']==key]; assert [r['mode'] for r in events]==['EXTEND']+['DECODE']*72
            totals=Counter(); layer_data=[]
            for l,k in enumerate(slots):
                if k==256:continue
                routes=[]
                for r in events:
                    f=f"{key}.l{l:02}.s{r['step']:03}.pt";routes.append(ids_from_trace(io.BytesIO(tar.extractfile(f).read())).ravel().tolist())
                pre,*steps=routes;mid=(len(pre)//16)*8
                a,b=pre[:mid],pre[mid:];assert len(a)>k and len(b)>k
                owners=placement(a,k)[0]; ref=placement(b,k)[0];cold=len(set(b)); freq=Counter(b)
                if cold>k:
                    loaded,waves,new=schedule(owners,[freq[e] for e in range(256)],k)
                    # Independently model the actual six-field writes in execution order.
                    state=owners.copy(); seen=[]
                    for lo,start,n,load in waves:
                        assert start==sum(freq[e] for e in range(lo))
                        for e in load:state[e-lo]=e
                        used=[e for e in range(lo,min(lo+k,256)) if freq[e]]; assert n==sum(freq[e] for e in used)
                        assert all(state[e-lo]==e for e in used);seen.extend(load)
                    assert len(seen)==loaded and all(e<0 or state[i]==e for i,e in enumerate(new))
                else:loaded,new=cold,ref
                m=dict(prefill_base=len(set(a))+cold,prefill_reuse=len(set(a))+loaded,decode_base=decode(ref,steps),decode_reuse=decode(new,steps),unsplit_decode=decode(placement(pre,k)[0],steps))
                totals.update(m);layer_data.append(dict(layer=l,slots=k,**m))
            assert totals['unsplit_decode']==reference[key]['lru_rows'];result[key]=dict(totals=totals,layers=layer_data)
    return dict(result=result,scope='Fixed actual route IDs; subdivide the sole observed extend into two adjacent token-aligned halves. These are hypothetical microbatches, not emitted service schedule or time measurements. Rows are six-field W8 payloads of 3164160 bytes; includes 72 subsequent observed decode steps retaining the resulting placement.')


if __name__=='__main__':print(json.dumps(replay(*map(Path,sys.argv[1:])),indent=2))

