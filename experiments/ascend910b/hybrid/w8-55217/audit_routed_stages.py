"""Summarize only the five sealed, matched cold-route fixtures from the routed reference."""
import argparse,json,math
from pathlib import Path

def audit(p):
    rows=[json.loads(line) for line in (p/'layers.jsonl').read_text().splitlines()];assert [r['layer'] for r in rows]==[0,10,20,30,39];assert (p/'exit').read_text().strip()=='0';assert all(not r['router_int8_differences'] and not r['router_scale_differences'] for r in rows);routes=sum(r['cold_routes'] for r in rows);assert routes==14523
    out={};keys=set(rows[0]['stages']);assert all(set(r['stages'])==keys for r in rows)
    for key in sorted(keys):
        stages=[r['stages'][key] for r in rows];n=sum(s['n'] for s in stages);dim=2048 if 'output' in key or 'down' in key else 1 if key.endswith('_scale') else 512 if 'activation' in key or 'swiglu' in key else 1024;assert n==dim*routes,(key,n,dim)
        energy=sum(s['reference_energy'] for s in stages);err=sum(s['squared_error'] for s in stages);out[key]=dict(elements=n,different=sum(s['different'] for s in stages),over_tolerance=sum(s['over_tolerance'] for s in stages),max_abs=max(s['max_abs'] for s in stages),rel_l2=math.sqrt(err/energy))
    return dict(cold_routes=routes,metrics=out,boundary='Real 1024-token prefill, five layers; actual routed quantizer. Individual cold-route outputs before weighting or finalization; not full-model logits.')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('run',type=Path);print(json.dumps(audit(a.parse_args().run),indent=2))
