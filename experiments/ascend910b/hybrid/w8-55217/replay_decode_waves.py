"""Count LRU page-ins when one decode batch spans several captured token waves."""
import hashlib,io,json,sys,tarfile
from pathlib import Path
from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement
from replay_slot_budget import misses,ROW


def simulate(start,steps,k):
    slots,_,ages=placement(start,k);clock=1;total=[]
    for ids in steps:
        n=0;route_limit=(k//8)*8
        for offset in range(0,len(ids),route_limit):
            clock+=1;rr=ids[offset:offset+route_limit];wanted=set(rr);lookup={e:v for v,e in enumerate(slots) if e>=0}
            cold=[e for e in dict.fromkeys(rr) if e not in lookup];victims=sorted((v for v,e in enumerate(slots) if e not in wanted),key=lambda v:(ages[v],v))[:len(cold)];assert len(cold)==len(victims)
            for v,e in zip(victims,cold):slots[v]=e;lookup[e]=v
            for e in wanted:ages[lookup[e]]=clock
            n+=len(cold)
        total.append(n)
    if all(len(ids)<=k for ids in steps):assert sum(total)==misses([start,*steps],[],k)[0]
    return total


def main(archive):
    result={};digest=hashlib.sha256()
    with tarfile.open(archive) as t:
        steps=[json.loads(s) for s in t.extractfile('actual-steps.jsonl').read().splitlines()];seal=json.load(t.extractfile('seal.json'));assert seal['new_tokens']==72 and seal['mtp'] is False
        for meta in seal['batches']:
            c=meta['concurrency'];name=f"{meta['split']}-c{c}";events=[s for s in steps if s['batch']==name];assert [v['mode'] for v in events]==['EXTEND']+['DECODE']*72
            routes=[[] for _ in range(40)]
            for s in events:
                for l,r in enumerate(routes):
                    filename=f"{name}.l{l:02}.s{s['step']:03}.pt";raw=t.extractfile(filename).read();digest.update(filename.encode());digest.update(hashlib.sha256(raw).digest());r.append(ids_from_trace(io.BytesIO(raw)).ravel().tolist())
            grid={}
            for k in (64,96,128,160,192):
                counts=[simulate(r[0],r[1:],k) for r in routes];per_step=list(map(sum,zip(*counts,strict=True)));grid[k]=dict(waves_per_layer_step=(8*c+k-1)//k,field_bytes_per_step=[n*ROW for n in per_step],mean_MiB_per_decode_step=sum(per_step)*ROW/(72*2**20),expert_table_GiB=k*40*ROW/2**30)
            result[name]=grid
    assert digest.hexdigest()=='b254065f8fd30f9d02be7df1bbdc8cd52e93f50f6f67bec77ad522152f9ce769'
    return dict(route_sha=digest.hexdigest(),workloads=result,scope='35B only. All 40 layers use the same tested slot count; no full-native layers. Exact logical six-field requests assuming published eager prefill ownership then device LRU. Actual PCIe traffic, net HBM, and latency require hardware measurement. The step count includes the frozen final scheduler step.')


if __name__=='__main__':print(json.dumps(main(Path(sys.argv[1])),indent=2))
