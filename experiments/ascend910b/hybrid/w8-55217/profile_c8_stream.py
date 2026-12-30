"""Partition an observed C8 client wall clock; never infer GPU occupancy from SSE."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def profile(cell):
    load=lambda name: json.loads((cell/name).read_bytes())
    meta=load('manifest.json'); summary=load('summary.json')
    rows=[json.loads(line) for line in (cell/'requests.jsonl').read_text().splitlines()]
    assert meta['cell']==dict(input_tokens=1024,output_tokens=128,concurrency=8,requests=40)
    assert summary['ok']==summary['attempted']==len(rows)==40 and summary['full_concurrency_seen']
    assert {r['seq'] for r in rows}==set(range(40)); rows.sort(key=lambda r:r['start'])
    changes=[]; gaps=[]; split=[]
    for r in rows:
        events=r['events']; assert r['ok'] and r['finish']=='length' and r['received']==sum(n for _,n in events)==128
        a,t,z,b=r['start'],events[0][0],events[-1][0],r['end']; assert a<=t<=z<=b
        for (x,n),(y,m) in zip(events,events[1:]):
            assert y>=x and n>0 and m>0
            # Event gaps aren't token gaps when server coalesces IDs.
            if n==m==1:gaps.append(y-x)
        changes.extend(((a,1,0),(t,0,1),(z,0,-1),(b,-1,0)))
        split.append((t-a,z-t,b-z))
    prev=rows[0]['start']; inflight=generating=0; dt=[0.0]*4
    for current,di,dg in sorted(changes):
        span=current-prev
        if span:
            assert 0<=generating<=inflight<=8
            dt[0 if not inflight else 1 if not generating else 2 if generating<8 else 3]+=span
        inflight+=di;generating+=dg;prev=current
    wall=sum(dt); assert not inflight and not generating and math.isclose(wall, summary['wall_s'])
    assert math.isclose(40*128/wall,summary['committed_tok_s']); ordered=sorted(gaps)
    def cohort(part):return dict(requests=len(part),median_ttft_s=median(x[0] for x in part),median_first_to_last_s=median(x[1] for x in part))
    return dict(image=meta['image'],tokens_per_s=40*128/wall,p95=summary['p95'],steady_decode=summary['steady_decode'],wall_s=wall,wall_partition_s=dict(zip(('no_inflight','inflight_without_open_output_span','one_to_seven_open_output_spans','eight_open_output_spans'),dt)),first_eight_by_start=cohort(split[:8]),rest_by_start=cohort(split[8:]),singleton_gap_count=len(gaps),singleton_gap_p50_ms=1000*median(gaps) if gaps else None,requests_sha256=hashlib.sha256((cell/'requests.jsonl').read_bytes()).hexdigest()),meta


def compare(base,candidate):
    a,ma=profile(base); b,mb=profile(candidate)
    for key in ('population_sha','input_sha','source_sha','client_sha','domain','cmd','scope','cell'):assert ma[key]==mb[key],key
    assert ma['container']!=mb['container'] and a['image']!=b['image']
    return dict(boundary='Client SSE: an output span is first to last committed event of a request. Concurrent prefill/compute/transport can occur within these spans. Not a device timeline or an operator attribution.',base=a,candidate=b,relative=dict(throughput=b['tokens_per_s']/a['tokens_per_s'],p95={k:v/a['p95'][k] for k,v in b['p95'].items()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);args=p.parse_args();print(json.dumps(compare(args.base,args.candidate),indent=2))
