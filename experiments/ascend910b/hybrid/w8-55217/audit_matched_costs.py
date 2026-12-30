"""Summarize paired official-mode experiments, separating prerequisites from deployment."""
import argparse,hashlib,json,math,statistics
from pathlib import Path

def audit(root):
    rd=lambda f:json.loads(f.read_bytes());jobs=rd(root/'plan/schedule.json')['measure'];rows=rd(root/'costs.json');assert len(jobs)==len(rows) and len({j['fixture_sha'] for j in jobs})==len(rows);rsha=hashlib.sha256((root/'plan/ranks.json').read_bytes()).hexdigest()
    for job,row in zip(jobs,rows):
        assert row['both_verified'] and all(row[k]==v for k,v in job.items());m=rd(root/(Path(job['file']).stem+'.json'));assert m['ranks_sha']==rsha and m['fixture_sha']==row['fixture_sha'] and m['layer']==row['layer'] and m['weight_bytes']==3164160*row['unique_cold']
        for mode,key in [('P_pinned','page_us'),('H1','hybrid_us')]:
            v=m['timing'][mode]['samples_us'];assert len(v)==100 and all(math.isfinite(x) and x>0 for x in v) and statistics.median(v)==row[key] and math.isfinite(m['max_abs'][mode]);
    def analyze(rows):
        p=[r['page_us'] for r in rows];h=[r['hybrid_us'] for r in rows];return dict(fixtures=len(rows),median_page_us=statistics.median(p),median_hybrid_us=statistics.median(h),num_hybrid_wins=sum(b<a for a,b in zip(p,h)),H_over_P_range=[min(b/a for a,b in zip(p,h)),max(b/a for a,b in zip(p,h))],cold_expert_range=[min(r['unique_cold'] for r in rows),max(r['unique_cold'] for r in rows)],cold_route_range=[min(r['cold_routes'] for r in rows),max(r['cold_routes'] for r in rows)])
    return dict(boundary='Layer replay including actual routed activations/outputs, identical initial 128 hot experts. P: pinned async physical copy and eager native compute; H1: one P core, packed W8 CPU + NPU hot graph. Not a service dispatch or 4-worker crossover; no table fitted.',ranks_sha=rsha,groups={f'{part}-C{c}':analyze([r for r in rows if r['split']==part and r['rows']==c]) for part in ('tune','heldout') for c in (8,16)},all=analyze(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);print(json.dumps(audit(p.parse_args().root),indent=2))
