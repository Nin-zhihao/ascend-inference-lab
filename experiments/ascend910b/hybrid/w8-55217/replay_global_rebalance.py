"""CPU replay of q36_engine.cu's batch-window swap budget on recorded routes.

The input is chronological; only completed windows can change future placement.
No device page-in, CPU time, or speed gain is inferred from this replay.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from causal_cold_routes import ids_from_trace
ROW=3164160

def place(owners,score,budget):
    changes=[]
    for layer,(slots,heat) in enumerate(zip(owners,score)):
        if len(changes)==budget:break
        order=np.argsort(-heat,kind='stable')[:len(slots)];victims=np.argsort(heat[slots],kind='stable');vi=0;resident=set(slots.tolist())
        for e in order:
            if e in resident:continue
            v=victims[vi];old=slots[v];
            if heat[old]>=heat[e]:break
            resident.remove(old);resident.add(e);slots[v]=e;changes.append((layer,int(v),int(old),int(e)));vi+=1
            if len(changes)==budget or vi==len(slots):break
        heat*=.5
    return changes

def run(seq,idx,prefill,initial,k,policy):
    hot=np.stack([np.argsort(-s,kind='stable')[:k] for s in initial]);score=prefill.astype(float).copy();post=place(hot,score,2048) if policy in ('prompt','periodic') else []; events=[];cold_routes=unique_misses=total=0;pending={};published=used=hits=0
    for step,allids in enumerate(seq,1):
        for layer,counts in enumerate(allids):
            mask=np.ones(256,dtype=bool);mask[hot[layer]]=False;cold_routes+=int(counts[mask].sum());unique_misses+=int(np.count_nonzero(counts[mask]));total+=int(counts.sum());score[layer]+=counts
            for e in np.flatnonzero(counts):
                key=(layer,e)
                if key in pending:
                    hits+=int(counts[e]);used+=not pending[key];pending[key]=True
        if step%32==0 and policy=='periodic':
            changes=place(hot,score,8);published+=len(changes);events.append(dict(window=step,trace_step=idx[step-1],swaps=changes))
            for layer,_,old,new in changes:pending.pop((layer,old),None);pending[layer,new]=False
    return dict(total_routes=total,cold_cpu_routes=cold_routes,unique_cold_expert_steps=unique_misses,prompt_swaps=len(post),decode_swaps=published,swap_logical_bytes=(len(post)+published)*ROW,decode_promotions_used_before_eviction_or_end=used,route_hits_on_decode_promotions=hits,decode_events=events)

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();seal=json.loads((a.run/'seal.json').read_text());assert seal['new_tokens']==72 and seal['mtp'] is False;steps=[json.loads(line) for line in (a.run/'actual-steps.jsonl').read_text().splitlines()];initial=np.zeros((40,256),dtype=np.int64);matrices={};dig=hashlib.sha256();train={v['split']:{n for b in seal['batches'] if b['split']==v['split'] for n in b['cases']} for v in seal['batches']};assert train['tune'].isdisjoint(train['heldout'])
    for b in seal['batches']:
        c=b['concurrency'];name=f"{b['split']}-c{c}";records=[s for s in steps if s['batch']==name];assert [s['step'] for s in records]==list(range(len(records)));dec=[];idx=[];prefill=np.zeros_like(initial);started=False
        for s in records:
            counts=np.empty_like(initial)
            for l in range(40):
                f=a.run/f"{name}.l{l:02}.s{s['step']:03}.pt";dig.update(f.name.encode());dig.update(hashlib.sha256(f.read_bytes()).digest());ids=ids_from_trace(f);counts[l]=np.bincount(ids.ravel(),minlength=256)
                if s['mode']=='DECODE':assert len(ids)==s['rows']
            if s['mode']=='DECODE':started=True;dec.append(counts);idx.append(s['step'])
            elif s['mode']=='EXTEND' and not started:prefill+=counts
            else:raise ValueError('unsupported interleaved or unclassified prefill')
        assert len(dec)>=64 and prefill.any();matrices[name]=(dec,idx,prefill)
        if b['split']=='tune':initial+=prefill
    results={name:{str(k):{pol:run(dec,idx,prefill,initial,k,pol) for pol in ('static','prompt','periodic')} for k in (64,96,128,160,192)} for name,(dec,idx,prefill) in matrices.items() if name.startswith('heldout-')}
    a.out.write_text(json.dumps(dict(route_sha=dig.hexdigest(),initial='tune prompt routes only; identical before each heldout prompt',scope='S3 causal CPU simulation on heldout ID counts; active scores start with observed heldout prompt, global prompt budget 2048, 8 swaps per 32 decode forwards across all layers, halve visited layers only; stable ID/slot tie-break (C++ equal-key order unspecified). Cold experts modeled as CPU. Does not measure copy, timing, HBM, or service speed.',results=results),indent=2))
if __name__=='__main__':main()
