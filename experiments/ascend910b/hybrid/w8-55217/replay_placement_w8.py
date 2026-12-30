"""Causal placement replay. Counts bytes only, never infers end-to-end speed from fewer misses."""
import argparse,collections,hashlib,json
from pathlib import Path
from causal_cold_routes import ids_from_trace
ROW=3164160

def rank(freq):return sorted(range(256),key=lambda e:(-freq[e],e))
def simulate(seq,initial,k,policy):
    slots=set(rank(initial)[:k]);score=collections.Counter(initial);last=dict.fromkeys(slots,-1);total=collections.Counter()
    for t,ids in enumerate(seq):
        needed=set(ids);old=set(slots);counts=collections.Counter(ids);miss=needed-old; total.update(steps=1,all_hit=int(not miss),routes=len(ids),cold_routes=sum(counts[e] for e in miss),demand=len(miss))
        if policy=='lru':
            # This replay is decode-only and unique experts must fit. Never evict a same-step consumer.
            if len(needed)>k:raise ValueError('replay requires explicit overflow model')
            victims=sorted(old-needed,key=lambda e:(last[e],e))[:len(miss)];slots.difference_update(victims);slots.update(miss);last.update({e:t for e in needed})
        elif policy in ('frequency','decayed_bounded'):
            if policy=='decayed_bounded':
                for e in score:score[e]*=.875
            score.update(counts);best=rank(score);goal=set(best[:k]);incoming=[e for e in best if e in goal-slots];outgoing=[e for e in reversed(best) if e in slots-goal]
            limit=1 if policy=='decayed_bounded' else len(incoming);incoming=incoming[:limit];outgoing=outgoing[:limit];slots.difference_update(outgoing);slots.update(incoming)
            # Demand rows staged this step may be retained. Others incur an additional proactive fetch.
            total['extra_prefetch']+=len(set(incoming)-miss);total['placements']+=len(incoming)
        elif policy!='static':raise ValueError(policy)
        assert len(slots)==k
    return dict(total,physical_bytes_lower_bound=(total['demand']+total['extra_prefetch'])*ROW)

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);p.add_argument('--fresh-fixture',action='store_true');a=p.parse_args();freq=collections.defaultdict(collections.Counter);groups=collections.defaultdict(list);sha=hashlib.sha256()
    if a.fresh_fixture:
        steps=[json.loads(i) for i in (a.run/'actual-steps.jsonl').read_text().splitlines()]; paths=[(s['batch'],s['step'],s['mode'],s['batch'].startswith('tune-'),lambda l,s=s:a.run/f"{s['batch']}.l{l:02}.s{s['step']:03}.pt") for s in steps]
    else:
        counters=collections.Counter();paths=[]
        for line in (a.run/'batch-observed.jsonl').read_text().splitlines():
            s=json.loads(line);c=int(s['requested']);i=counters[c];counters[c]+=1;paths.append((f'c{c}',i,s['mode'],c in (1,4),lambda l,c=c,i=i:a.run/f'route-c{c}-{l:02}-{i:03}.pt'))
    for batch,i,mode,train,fn in paths:
        for l in range(40):
            f=fn(l);sha.update(f.name.encode());sha.update(hashlib.sha256(f.read_bytes()).digest());ids=ids_from_trace(f).flatten().tolist()
            if train:freq[l].update(ids)
            elif mode=='DECODE':groups[batch,l].append(ids)
    results={};
    for batch in sorted({b for b,_ in groups}):
        for k in (64,96,128,160,192):
            for policy in ('static','lru','frequency','decayed_bounded'):
                sums=collections.Counter()
                for l in range(40):sums.update(simulate(groups[batch,l],freq[l],k,policy))
                results[f'{batch}:{k}:{policy}']=dict(sums)
    a.out.write_text(json.dumps(dict(policy_inputs_sha=sha.hexdigest(),disjoint_fixture=a.fresh_fixture,scope='Decode replay; fresh warm initial hot set per batch/layer, no online tuning. Static/frequency policies assume ephemeral demand staging; staging capacity, remap, latency, overlap and graph overhead excluded. Byte estimates only.',results=results),indent=2))
if __name__=='__main__':main()
