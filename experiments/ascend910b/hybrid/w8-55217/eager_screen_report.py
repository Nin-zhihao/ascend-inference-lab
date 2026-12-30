"""Compare completed screen cells of one eager baseline/candidate pair (not G3)."""
import argparse,json,math
from pathlib import Path
from w8_service_cell import QUICK

def load(p):return json.loads(p.read_bytes())
def compare(base,cand):
    out=[];identities=[set(),set()]
    for (n,o),cs in QUICK.items():
        for c in cs:
            a,b=[root/'cells'/f'{n}-{o}-c{c}' for root in (base,cand)];ma,mb=[load(r/'manifest.json') for r in (a,b)]
            for k in ('scope','population_sha','source_sha','input_sha','domain','cell','client_sha'):assert ma[k]==mb[k],k
            assert ma['scope']=='quick' and ma['container']!=mb['container'] and ma['image']!=mb['image'];[v.add((m['container'],m['image'])) for v,m in zip(identities,(ma,mb))];sa,sb=[load(r/'summary.json') for r in (a,b)]
            for s in (sa,sb):assert s['ok']==s['attempted']==max(30,5*c) and s['full_concurrency_seen'] and s['observed']['graph_steps']==0 and s['steady_decode']['tokens']>0
            metrics=lambda s:dict(committed_tok_s=s['committed_tok_s'],middle_decode_tok_s=s['steady_decode']['tok_s'],**s['p95']);va,vb=metrics(sa),metrics(sb);assert all(math.isfinite(x) and x>0 for x in [*va.values(),*vb.values()]);out.append(dict(input=n,output=o,concurrency=c,requests=sa['ok'],base=va,candidate=vb,ratio={k:vb[k]/v for k,v in va.items()}))
    assert all(len({image for cid,image in arm})==1 for arm in identities)
    for arm,root in zip(identities,(base,cand)):
        allowed={load(root/'container.json')[0]['Id']}
        if root==base and (root/'reused-cells').exists():
            from screen_checkpoint import previous_cell
            for line in (root/'reused-cells').read_text().splitlines():
                cell,prior=line.split();prior=root.parent/prior;assert prior.name=='screen-base.FwEkGB' and previous_cell(prior,cell) and (root/'cells'/cell).resolve()==(prior/'cells'/cell).resolve();allowed.add(load(prior/'container.json')[0]['Id'])
        assert {cid for cid,image in arm}==allowed
    return dict(scope='Quick screen, reused completed baseline cells retain original process identity. Not formal G3.',processes=[sorted(arm) for arm in identities],cells=out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);a=p.parse_args();print(json.dumps(compare(a.base,a.candidate),indent=2))
