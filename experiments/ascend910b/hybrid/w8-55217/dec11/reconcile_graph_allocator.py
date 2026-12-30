"""Reconcile pairwise B0 and gather peaks with aligned allocator state at each identical forward."""
import hashlib,json,statistics,sys,tarfile
from pathlib import Path
GIB=2**30


def audit(root):
    archive=root/'graph-g2-audit.tgz'; sealed=json.loads((root/'result.json').read_bytes());res=[]
    with tarfile.open(archive) as t:
        def obj(path):return json.load(t.extractfile(path))
        def lines(path):return list(map(json.loads,t.extractfile(path)))
        order=[s.decode().split() for s in t.extractfile(root.name+'/order')];assert [a for a,_ in order]==['graph-base','graph-gather','graph-gather','graph-base','graph-base','graph-gather']
        for index,r in enumerate(sealed['rounds']):
            pair=dict(order[2*index:2*index+2]);a,b=(pair[k] for k in ('graph-base','graph-gather'));series=[]
            for tag,f in [('base',a),('candidate',b)]:
                js=lines(f+'/allocator-window.jsonl');window=obj(f+'/g2-window.json');valid=[v for v in js if window['start']<=v['epoch']<=window['end']];assert len(valid)==len(js)==66 and all(v['reserved']>=v['allocated']>0 for v in valid);assert max(v['peak_reserved'] for v in valid)==r[tag]['max_allocator_reserved'] and max(v['peak_allocated'] for v in valid)==r[tag]['max_allocator_allocated'];series.append(valid)
            schedule_a=lines(a+'/ordered-steps.jsonl');schedule_b=lines(b+'/ordered-steps.jsonl');assert len(schedule_a)==len(schedule_b)==66 and schedule_a==schedule_b
            deltas=[dict(step=i,mode=stage['mode'],delta_allocated=(x['allocated']-y['allocated'])/GIB,delta_reserved=(x['reserved']-y['reserved'])/GIB,extra_reserved_unused=((y['reserved']-y['allocated'])-(x['reserved']-x['allocated']))/GIB) for i,(stage,x,y) in enumerate(zip(schedule_a,*series,strict=True))];assert all(abs(v['delta_allocated']-v['delta_reserved']-v['extra_reserved_unused'])<1e-7 for v in deltas)
            physical=(r['base']['expert_physical_bytes']-r['candidate']['expert_physical_bytes'])/GIB;reserved=deltas[0]['delta_reserved'];assert all(v['delta_reserved']==reserved for v in deltas);board=r['reduction_gib'];res.append(dict(pair=pair,gross_expert_reduction_gib=physical,net_board_saving_gib=board,allocator_reserved_saving_gib=reserved,board_saving_minus_allocator_reserved_saving_gib=board-reserved,per_forward=deltas))
    return dict(rounds=res,scope='B0 minus candidate except extra_reserved_unused, which is candidate minus B0. The 66 same-schedule post-forward counters describe the reported allocator cache, not the live allocation at the instant of maximum board usage. The gap does not identify fragmentation, reclaimability, a leak, or a separate graph-pool allocation.')

if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
