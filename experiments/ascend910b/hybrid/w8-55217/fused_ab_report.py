"""Summarize measured component cost; a better no-op is not a service promotion."""
import argparse,json,math,statistics
from pathlib import Path

def report(root):
    g=json.loads((root/'bytes.json').read_text());assert g['fields']==6 and len(g['graph_replays'])==5 and all(r['verified_bytes']==5*3164160 for r in g['graph_replays']); rows=[]
    for c in (8,16):
        data=[json.loads(i) for i in (root/f'c{c}.jsonl').read_text().splitlines()];assert {r['scenario'] for r in data}=={'hit','mixed','cold'} and len(data)==3
        for r in data:
            assert r['c']==c and r['logical_bytes']==3164160*r['miss'];sc=r['cases'];assert set(sc)=={'six','one','full'}
            for k,v in sc.items():assert len(v['samples_us'])==100 and all(math.isfinite(x) and x>0 for x in v['samples_us']) and statistics.median(v['samples_us'])==v['p50_us']
            one=sc['one']['p50_us']; old=sc['six']['p50_us'];b=sc['full']['p50_us'];rows.append(dict(c=c,case=r['scenario'],miss=r['miss'],baseline_us=b,six_us=old,fused_us=one,fused_p95_us=sc['one']['p95_us'],six_p95_us=sc['six']['p95_us'],speedup=old/one,vs_full_time=one/b))
    return dict(boundary='Layer 0, C8/C16 same-mode paired timing, not whole-model speedup',physical_byte_gate=True,rows=rows,all_hit_within_five_pct=all(r['vs_full_time']<=1.05 for r in rows if r['case']=='hit'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);print(json.dumps(report(p.parse_args().root),indent=2))
