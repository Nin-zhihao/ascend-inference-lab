"""Allocate the same W8 physical slot budget across layers using tune traces only.

Each layer still admits <=16 Top8 decode rows (>=128 slots). P loss = unique
on-demand LRU admissions; H loss = cold routes on a static popularity set.
Only compare allocations within each loss and identical prefill handoff settings.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement
WIDTHS=(128,144,160,176,192);ROW=3164160;L=40

def allocate(per_layer,budget):
    prev={0:(0,())}
    for curve in per_layer:
        nxt={}
        for used,(loss,path) in prev.items():
            for k,val in curve.items():
                b=used+k
                if b>budget:continue
                q=(loss+val,path+(k,));
                if b not in nxt or q<nxt[b]:nxt[b]=q
        prev=nxt
    if budget not in prev:raise ValueError('infeasible graph-safe budget')
    return list(prev[budget][1])

def native_budget(curves,budget):
    prev={(0,0):(0,())}
    for curve in curves:
        nxt={}
        for (used,native),(loss,path) in prev.items():
            for k,val in (*curve.items(),(256,0)):
                cost=used+k;count=native+(k==256)
                if cost>budget or count>4:continue
                q=(loss+val,path+(k,));key=(cost,count)
                if key not in nxt or q<nxt[key]:nxt[key]=q
        prev=nxt
    return list(prev[budget,4][1])

def misses(steps,hot,k):
    residents,_,_=placement(steps[0],k); age={e:0 for e in residents if e>=0};static=set(hot[:k]);cold=page=0
    for n,ids in enumerate(steps[1:],1):
        wanted=set(ids);assert len(ids)<=k;absent=[e for e in dict.fromkeys(ids) if e not in age];page+=len(absent);cold+=sum(e not in static for e in ids)
        # Device _apply_lru protects every current consumer first; misses are
        # processed in route order, and minimum physical slot breaks age ties.
        targets=sorted((v for v,e in enumerate(residents) if e not in wanted),key=lambda v:(age.get(residents[v],-1),v))[:len(absent)]
        for e,v in zip(absent,targets):
            previous=residents[v]
            if previous>=0:del age[previous]
            residents[v]=e
        age.update(dict.fromkeys(wanted,n))
    return page,cold

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);p.add_argument('--tune-plan',type=Path);p.add_argument('--four-native',action='store_true');a=p.parse_args();seal=json.loads((a.run/'seal.json').read_text());assert seal['new_tokens']==72 and seal['mtp'] is False;rows=[json.loads(i) for i in (a.run/'actual-steps.jsonl').read_text().splitlines()];freq=np.zeros((L,256),dtype=np.int64);sha=hashlib.sha256();data={}
    for item in seal['batches']:
        if a.tune_plan and item['split']!='tune':continue
        name=f"{item['split']}-c{item['concurrency']}";steps=[s for s in rows if s['batch']==name];assert len(steps)>=65;seq=[[] for _ in range(L)];started=False
        for s in steps:
            if s['mode']=='DECODE':started=True
            else:assert s['mode']=='EXTEND' and not started
            for layer in range(L):
                f=a.run/f"{name}.l{layer:02}.s{s['step']:03}.pt";sha.update(f.name.encode());sha.update(hashlib.sha256(f.read_bytes()).digest());ids=ids_from_trace(f).ravel().tolist()
                if s['mode']=='EXTEND':
                    if item['split']=='tune':freq[layer]+=np.bincount(ids,minlength=256)
                    seq[layer]=[ids] # host fallback rebuilds on the most recent prefill wave
                else:seq[layer].append(ids)
        data[name]=seq
    ranks=np.argsort(-freq,axis=1,kind='stable').tolist();costs={name:[{k:misses(layer,ranks[l],k) for k in WIDTHS} for l,layer in enumerate(seq)] for name,seq in data.items()};results={}
    for j,key in enumerate(('page_miss_rows','cpu_cold_routes')):
        tune=[{k:sum(costs[name][l][k][j] for name in ('tune-c8','tune-c16')) for k in WIDTHS} for l in range(L)];selected=(native_budget if a.four_native else allocate)(tune,160*L);assert sum(selected)==6400;evals={}
        for name,ls in costs.items():
            baseline=sum(layer[160][j] for layer in ls);new=sum(layer[k][j] for layer,k in zip(ls,selected) if k!=256);evals[name]=dict(uniform=baseline,adaptive=new,relative_reduction=1-new/baseline)
        results[key]=dict(selected=selected,counts=evals)
    if a.tune_plan:
        from w8_slot_schedule import CHECKPOINT
        assert set(data)=={'tune-c8','tune-c16'};v=results['page_miss_rows']['selected'];a.tune_plan.write_text(json.dumps(dict(version=(2 if a.four_native else 1),native_layers=4 if a.four_native else 0,objective='page_miss_rows',fit_split='tune',checkpoint_index_sha=CHECKPOINT,training_routes_sha=sha.hexdigest(),slots=v),sort_keys=True));return
    a.out.write_text(json.dumps(dict(route_sha=sha.hexdigest(),scope='One 72-output workload per split/concurrency. W8 six fields; physical slot capacity exactly equal (min 128 to retain 16x8 graph cover). P uses causal LRU starting from the last prefill physical wave; K counts static cold routes from tune-only popularity. No timings, no HBM or full-model claims.',budget_per_layer_mean=160,expert_hbm_bytes=6400*ROW,results=results),indent=2))
if __name__=='__main__':main()
