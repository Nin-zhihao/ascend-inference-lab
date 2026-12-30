"""Freeze one cache eviction rule on tune routes; evaluate untouched once on heldout."""
import collections,hashlib,io,json,sys,tarfile
from pathlib import Path
from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement
from replay_paging_ceiling import ROW

# Fix variants before fitting. Only victims change: same handoff, leases and missed bytes.
RULES=('lru','lfu8','lfu32','lfu64','freq2_lru','lru2')

def count(trace,k,rule):
    start,*ss=trace;slots=placement(start,k)[0];age=dict.fromkeys((e for e in slots if e>=0),0);hist=collections.Counter();history=collections.deque();prior={};total=0
    window={'lfu8':8,'lfu32':32,'lfu64':64,'freq2_lru':32}.get(rule,1)
    for t,rr in enumerate(ss,1):
        wanted=set(rr);absent=[e for e in dict.fromkeys(rr) if e not in age];assert len(wanted)<=k
        def rank(v):
            e=slots[v];last=age.get(e,-1);empty=e!=-1
            if rule=='lru':return empty,last,v
            if rule=='lru2':return empty,prior.get(e,-1),last,v
            if rule=='freq2_lru':return empty,min(2,hist[e]),last,v
            return empty,hist[e],last,v
        order=sorted((v for v,e in enumerate(slots) if e not in wanted),key=rank)[:len(absent)];assert len(order)==len(absent);total+=len(absent)
        for e,v in zip(absent,order):
            old=slots[v];age.pop(old,None);prior.pop(old,None);slots[v]=e
        for e in wanted:prior[e]=age.get(e,-1);age[e]=t
        history.append(wanted);hist.update(wanted)
        if len(history)>window:hist.subtract(history.popleft())
    return total

def main(archive,plan,oracle,stage,output):
    p=Path(plan);sha=lambda b:hashlib.sha256(b).hexdigest();raw=p.read_bytes();assert sha(raw)=='5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f';caps=json.loads(raw)['slots'];ceil=json.loads(Path(oracle).read_bytes());frozen=Path(output)/'tune.json';script=sha(Path(__file__).read_bytes());train=stage=='tune';assert train or stage=='heldout';selected=None if train else json.loads(frozen.read_bytes());assert train or selected['script_sha']==script
    with tarfile.open(archive,'r:') as tar:
        read=lambda f:tar.extractfile(f).read();records=list(map(json.loads,read('actual-steps.jsonl').splitlines()));tables={};dig=hashlib.sha256()
        for c in (8,16):
            name=f'{stage}-c{c}';rows=[r for r in records if r['batch']==name];trace=[[] for _ in caps]
            for s in rows:
                for l in range(40):
                    fn=f"{name}.l{l:02}.s{s['step']:03}.pt";rr=read(fn);dig.update(fn.encode());dig.update(hashlib.sha256(rr).digest());x=ids_from_trace(io.BytesIO(rr)).ravel().tolist()
                    if s['mode']=='EXTEND':assert len(trace[l])<=1;trace[l]=[x]
                    else:assert s['mode']=='DECODE' and len(x)==8*c;trace[l].append(x)
            # Keep current physical native layers; do not charge artificial cold misses there.
            policy=RULES if train else list(dict.fromkeys(('lru',selected['rule'])))
            counts={rule:sum(count(tr,k,rule) for tr,k in zip(trace,caps) if k!=256) for rule in policy};assert counts['lru']==ceil['by_workload'][name]['lru_rows'] and min(counts.values())>=ceil['by_workload'][name]['ideal_rows'];tables[name]=counts
        if train:
            best=min(RULES,key=lambda r:sum(cell[r] for cell in tables.values()));res=dict(rule=best,selection='minimum total tune C8+C16 miss bytes; tie favors earlier rule, first is LRU',script_sha=script,route_sha=dig.hexdigest(),counts=tables)
        else:res=dict(frozen_sha=sha(frozen.read_bytes()),rule=selected['rule'],counts=tables,route_sha=dig.hexdigest(),miss_byte_reduction={n:1-v[selected['rule']]/v['lru'] for n,v in tables.items()},scope='Post-prefill decode only. File seal and selected policy fixed before heldout. No latency or bandwidth claim.')
    with (Path(output)/f'{stage}.json').open('x') as f:json.dump(res,f,indent=2)

if __name__=='__main__':main(*sys.argv[1:])
