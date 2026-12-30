"""Bound miss bytes on frozen routes with batch-protected, farthest-future eviction."""
import argparse,hashlib,io,json,tarfile
from collections import Counter
from pathlib import Path
from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement
from replay_slot_budget import misses

ROW=3164160

def offline(steps,initial,k):
    wanted=[set(rr) for rr in steps];assert all(len(s)<=k for s in wanted)
    resident=set(initial)-{-1};assert len(resident)<=k
    next_at={};look=[None]*len(steps);inf=len(steps)+1
    for i in reversed(range(len(steps))):
        look[i]=next_at.copy();next_at.update(dict.fromkeys(wanted[i],i))
    counts=[]
    for i,req in enumerate(wanted):
        cold=req-resident;spill=max(0,len(resident)+len(cold)-k)
        evict=sorted(resident-req,key=lambda e:(-look[i].get(e,inf),e))[:spill];assert len(evict)==spill
        resident.difference_update(evict);resident.update(cold);assert req<=resident and len(resident)<=k;counts.append(len(cold))
    return counts

def main(archive,plan,prior):
    raw=plan.read_bytes();assert hashlib.sha256(raw).hexdigest()=='5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f';k_by_layer=json.loads(raw)['slots'];assert sum(k_by_layer)==6400;known=json.loads(prior.read_bytes());expected=known['results']['page_miss_rows']['counts'];digest=hashlib.sha256();out={}
    with tarfile.open(archive,'r:') as tar:
        read=lambda f:tar.extractfile(f).read();seal=json.loads(read('seal.json'));assert seal['new_tokens']==72 and seal['mtp'] is False;records=list(map(json.loads,read('actual-steps.jsonl').splitlines()));
        for item in seal['batches']:
            name=f"{item['split']}-c{item['concurrency']}";steps=[v for v in records if v['batch']==name];seq=[[] for _ in range(40)]
            for s in steps:
                for layer in range(40):
                    fn=f"{name}.l{layer:02}.s{s['step']:03}.pt";rr=read(fn);digest.update(fn.encode());digest.update(hashlib.sha256(rr).digest());ids=ids_from_trace(io.BytesIO(rr)).ravel().tolist()
                    if s['mode']=='EXTEND':assert len(seq[layer])<2;seq[layer]=[ids]
                    else:assert s['mode']=='DECODE' and seq[layer] and len(ids)==8*item['concurrency'];seq[layer].append(ids)
            layers=[]
            for layer,(k,routes) in enumerate(zip(k_by_layer,seq,strict=True)):
                if k==256:continue
                start,*decode=routes;initial=placement(start,k)[0];lru,_=misses(routes,[],k);lower=sum(offline(decode,initial,k));compulsory=len(set().union(*map(set,decode))-(set(initial)-{-1}));assert compulsory<=lower<=lru;layers.append(dict(layer=layer,k=k,lru=lru,clairvoyant=lower,not_initially_present=compulsory))
            a=sum(r['lru'] for r in layers);b=sum(r['clairvoyant'] for r in layers);assert a==expected[name]['adaptive'];out[name]=dict(decode_steps=len(seq[0])-1,lru_rows=a,ideal_rows=b,lru_GiB=a*ROW/2**30,ideal_GiB=b*ROW/2**30,maximum_reducible_fraction=1-b/a,unavoidable_fraction=b/a,layers=layers)
    assert digest.hexdigest()==known['route_sha'];return dict(route_sha=digest.hexdigest(),scope='Batch consumers must coexist; same frozen post-prefill ownership and layer capacities, no CPU compute, no speculative prefetch. Minimum demand-load bytes in this model, not measured bandwidth, latency or a deployable policy.',by_workload=out)

if __name__=='__main__':
    import sys
    print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2))
