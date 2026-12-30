"""Bounded, causal next-layer prefetch replay with paid wrong predictions and evictions."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from causal_cold_routes import ids_from_trace
ROW=3164160

def read_steps(root,fresh):
    seen=collections.Counter();freq=np.zeros((40,256),np.int64);co=np.zeros((39,256,256),np.int64);seq=collections.defaultdict(list);digest=hashlib.sha256();ntrain=0
    path=root/('actual-steps.jsonl' if fresh else 'batch-observed.jsonl')
    for line in path.read_text().splitlines():
        obs=json.loads(line);c=obs.get('rows');batch=obs['batch'] if fresh else 'c'+obs['requested'];idx=obs['step'] if fresh else seen[batch];seen[batch]+=1;train=batch.startswith('tune-') if fresh else batch in ('c1','c4');selected=batch in (('heldout-c8','heldout-c16') if fresh else ('c8','c16'));mode=obs['mode']
        if not train and not (selected and mode=='DECODE'):continue
        layers=[]
        for l in range(40):
            f=root/(f'{batch}.l{l:02}.s{idx:03}.pt' if fresh else f'route-{batch}-{l:02}-{idx:03}.pt');digest.update(f.name.encode());digest.update(hashlib.sha256(f.read_bytes()).digest());ids=ids_from_trace(f);layers.append(ids)
            if train:freq[l]+=np.bincount(ids.ravel(),minlength=256)
        assert len({ids.shape for ids in layers})==1
        if train:
            for l,(a,b) in enumerate(zip(layers,layers[1:])):
                # Co-occurrence of expert IDs on the same token; normalise per source row below.
                np.add.at(co[l],(a[:,:,None],b[:,None,:]),1)
            ntrain+=1
        else:assert len(layers[0])==c;seq[batch].append(layers)
    assert ntrain and seq and all(freq.sum(axis=1)>0);return freq,co,seq,digest.hexdigest()

def sim(freq,co,seq,k,prefetch):
    hot=[set(np.argsort(-f,kind='stable')[:k].tolist()) for f in freq];age=[dict.fromkeys(v,-1) for v in hot];stats=collections.Counter();probs=co/np.maximum(co.sum(2,keepdims=True),1);pending=[set() for _ in hot];ever=[{} for _ in hot];clock=0
    for layers in seq:
        for l,ids in enumerate(layers):
            clock+=1;need=set(ids.ravel().tolist());assert len(need)<=k;st=hot[l];last=age[l];missing=sorted(need-st);stats['demand']+=len(missing);stats['hits_on_predictions']+=len(need&pending[l]);stats['unused_predictions']+=len(pending[l]-need);pending[l].clear()
            for e in need & ever[l].keys():ever[l][e]=True
            victims=sorted(st-need,key=lambda e:(last[e],e))[:len(missing)];
            for e in victims:
                if e in ever[l]:stats['eventual_used']+=ever[l].pop(e)
            st.difference_update(victims);st.update(missing);last.update({e:clock for e in need});assert len(st)==k
            if prefetch and l<39:
                # Only this layer's IDs and tune-fitted probabilities are visible.
                counts=np.bincount(ids.ravel(),minlength=256);active=np.flatnonzero(counts);score=(probs[l,active]*counts[active,None]).sum(0);target=hot[l+1];nextage=age[l+1];pred=[int(e) for e in np.argsort(-score,kind='stable') if e not in target and score[e]>0][:prefetch];evict=sorted(target,key=lambda e:(nextage[e],e))[:len(pred)]
                for e in evict:
                    if e in ever[l+1]:stats['eventual_used']+=ever[l+1].pop(e)
                ever[l+1].update(dict.fromkeys(pred,False));target.difference_update(evict);target.update(pred);nextage.update({e:clock for e in pred});pending[l+1].update(pred);stats['prefetched']+=len(pred);assert len(target)==k
    stats['eventual_used']+=sum(sum(m.values()) for m in ever);assert stats['hits_on_predictions']<=stats['eventual_used']<=stats['prefetched']
    assert stats['prefetched']==stats['hits_on_predictions']+stats['unused_predictions'];return dict(on_demand=stats['demand'],prefetched=stats['prefetched'],next_layer_used=stats['hits_on_predictions'],next_layer_unused=stats['unused_predictions'],used_before_eviction_or_end=stats['eventual_used'],never_used=stats['prefetched']-stats['eventual_used'],all_bytes=(stats['demand']+stats['prefetched'])*ROW,on_demand_bytes=stats['demand']*ROW)

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);p.add_argument('--fresh',action='store_true');a=p.parse_args();freq,co,seq,sha=read_steps(a.run,a.fresh);results={}
    for batch,s in seq.items():
        for k in (128,160):
            r={str(limit):sim(freq,co,s,k,limit) for limit in (0,1,2)}; results[f'{batch}:{k}']=r
    a.out.write_text(json.dumps(dict(route_sha=sha,disjoint_inputs=a.fresh,steps={k:len(v) for k,v in seq.items()},scope='Offline route replay, per-layer LRU, no overflow for evaluated decode steps. Next-layer prefetch uses same-token source-to-target associations from tune only. Counts six-field transfer bytes including speculative misses, not actual transfer overlap or service latency.',results=results),indent=2))
if __name__=='__main__':main()
