"""Replay observed first decode after the last prompt wave, including slot overwrites."""
import argparse,collections,hashlib,json
from pathlib import Path
from causal_cold_routes import ids_from_trace
from w8_prefill_ownership import tables

def placement(flat,k):
    ids=list(dict.fromkeys(int(e) for e in flat));out=[-1]*k
    if len(ids)<=k:
        out[:len(ids)]=ids
    else:
        for e in sorted(ids):out[e%k]=e
    return tables(out,256)

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);p.add_argument('--fresh',action='store_true');a=p.parse_args();raw=[json.loads(i) for i in (a.run/('actual-steps.jsonl' if a.fresh else 'batch-observed.jsonl')).read_text().splitlines()];groups=collections.defaultdict(list);counts=collections.Counter();dig=hashlib.sha256();ans=[]
    for s in raw:
        name=s.get('batch') if a.fresh else 'c'+s['requested'];idx=s.get('step',counts[name]);counts[name]+=1;groups[name].append((s,idx))
    for batch,steps in groups.items():
        if batch not in ('c8','c16','heldout-c8','heldout-c16'):continue
        prev=None;seen=False
        for s,idx in steps:
            if s['mode']=='EXTEND': prev=idx;continue
            if s['mode']!='DECODE' or prev is None:continue
            per=[]
            for l in range(40):
                def rd(t):
                    f=a.run/(f'{batch}.l{l:02}.s{t:03}.pt' if a.fresh else f'route-{batch}-{l:02}-{t:03}.pt');dig.update(f.name.encode());dig.update(hashlib.sha256(f.read_bytes()).digest());return ids_from_trace(f).ravel()
                before,after=rd(prev),rd(idx);req=set(after.tolist());
                for k in (64,96,128,160,192):
                    # If previous step itself used the device, the comparison does
                    # not apply; oversized decode also cannot use captured handoff.
                    if len(before)<=k or len(after)>k:continue
                    owners,reverse,_=placement(before,k);hit={e for e in req if reverse[e]!=-1};per.append(dict(k=k,layer=l,prefill_unique=len(set(before.tolist())),occupied=sum(e>=0 for e in owners),cold_reset=len(req),cold_handoff=len(req-hit),saved_bytes=3164160*len(hit)))
            ans.append(dict(batch=batch,previous=prev,decode=idx,layers=per));prev=None;seen=True
        assert seen,batch
    assert ans;res={}
    for run in ans:
        for k in (64,96,128,160,192):
            vals=[r for r in run['layers'] if r['k']==k];
            if vals:res[f"{run['batch']}:{run['decode']}:{k}"]={key:sum(r[key] for r in vals) for key in ('cold_reset','cold_handoff','saved_bytes')}
    a.out.write_text(json.dumps(dict(records=ans,summary=res,route_sha=dig.hexdigest(),disjoint=a.fresh,scope='Observed route IDs; same physical prefill wave and empty initial eager controller. First subsequent device decode only. Transfer estimate, not hardware time or steady-state hit rate.'),indent=2))
if __name__=='__main__':main()
