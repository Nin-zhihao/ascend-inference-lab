"""Trace the first differing committed token to its two unmodified logits rows."""
import argparse,collections,json,math
from pathlib import Path
KEYS=[f'g2-fixed-{i:02}' for i in range(8)]
def load(r):
    outs=json.loads((r/'g2-output-ids.json').read_text());traces=collections.defaultdict(list);schedule=[]
    for line in (r/'ordered-steps.jsonl').read_text().splitlines():
        j=json.loads(line);n=len(j['rids']);assert 0<n and len(set(j['rids']))==n and set(j['rids']).issubset(KEYS)
        assert all(len(j[k])==n for k in ('seq_lens','req_slots','top2','scores'))
        schedule.append((j['mode'],j['rids'],j['seq_lens'],j['req_slots']))
        for rid,pos,slot,top,scores in zip(j['rids'],j['seq_lens'],j['req_slots'],j['top2'],j['scores'],strict=True):
            assert all(math.isfinite(x) for x in scores) and len(top)==len(scores)==2
            traces[rid].append(dict(pos=pos,slot=slot,mode=j['mode'],batch=n,top2=top,scores=scores,margin=scores[0]-scores[1]))
    assert len(outs)==8 and all(len(t)==64 for t in outs)
    return outs,traces,schedule
def compare(a,b):
    x,tx,sx=load(a);y,ty,sy=load(b);records=[]
    for rid,l,r in zip(KEYS,x,y,strict=True):
        diff=next((i for i in range(64) if l[i]!=r[i]),None)
        if diff is None:continue
        pos=1024+diff
        rows=[]
        for t,token in [(tx,l[diff]),(ty,r[diff])]:
            match=[v for v in t[rid] if v['pos']==pos];rows.append(dict(committed=token,candidates=match,unique_argmax_matches=len(match)==1 and match[0]['top2'][0]==token))
        records.append(dict(rid=rid,step=diff,shared_prefix_len=diff,before=rows[0],after=rows[1]))
    return dict(a=a.name,b=b.name,identical_schedule=sx==sy,events=[len(sx),len(sy)],same_outputs=8-len(records),first_differences=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('a',type=Path);p.add_argument('b',type=Path);v=p.parse_args();print(json.dumps(compare(v.a,v.b),indent=2))
