"""Recover scheduler result-report timing for a sealed C8 cell from Docker timestamps."""
import argparse
import collections
import datetime
import gzip
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path


def batches(log):
    return [s for s in log.splitlines() if re.search(r'\] (Prefill|Decode) batch,',s)]


def collect_run(root, arm):
    role=arm['role'];run=root/arm['run'];cell=run/'cells/1024-128-c8'
    cid=json.loads((run/'container.json').read_bytes())[0]['Id']
    assert cid==json.loads((cell/'manifest.json').read_bytes())['container']
    raw=subprocess.check_output(['sudo','-n','docker','logs','--timestamps',cid],stderr=subprocess.STDOUT).decode()
    logs=batches(raw); messages=[s.split(' ',1)[1] for s in logs];window=batches((cell/'server-window.log').read_text())
    hits=[i for i,m in enumerate(messages) if m==window[0] and messages[i:i+len(window)]==window]
    assert len(hits)==1 and sum('Decode batch,' in s for s in window)==arm['observed']['steps']
    data=dict(id=cid,role=role,run=arm['run'],window_sha=hashlib.sha256((cell/'server-window.log').read_bytes()).hexdigest(),
              committed_wall_s=json.loads((cell/'summary.json').read_bytes())['wall_s'],logs=logs[hits[0]:hits[0]+len(window)])
    return data


def collect(root, out):
    for arm in json.loads((root/'gather-graph.SVViTe/summary.json').read_bytes())['arms']:
        role=arm['role'];data=collect_run(root,arm)
        with gzip.open(out/(role+'.json.gz'),'wt') as f:json.dump(data,f)


def analyze(data):
    rec=[]
    for line in data['logs']:
        stamp,msg=line.split(' ',1);t=datetime.datetime.fromisoformat(stamp.replace('Z','+00:00')).timestamp()
        if 'Prefill batch,' in msg:
            n,tok,cache=map(int,re.search(r'#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',msg).groups());assert cache==0;rec.append((t,'P',n,tok))
        else:
            assert '#running-req: 8,' in msg and 'npu graph: True' in msg;rec.append((t,'D',0,0))
    assert sum(r[3] for r in rec)==40960 and sum(r[2] for r in rec)==40
    assert rec[0][1]=='P' and rec[-1][1]=='D' and all(b[0]>=a[0] for a,b in zip(rec,rec[1:]))
    groups=[]; group=None
    for t,kind,n,tok in rec:
        if group is None or (kind=='P' and group['d']):
            group=dict(first_prefill=t,last_prefill=t,first_decode=None,last_decode=None,p=0,d=0,inputs=0);groups.append(group)
        if kind=='P':group['last_prefill']=t;group['inputs']+=tok;group['p']+=1
        else:
            if group['first_decode'] is None:group['first_decode']=t
            group['last_decode']=t;group['d']+=1
    assert len(groups)==5 and all(g['inputs']==8192 and 127<=g['d']<=128 for g in groups)
    spans=[g['last_decode']-g['first_decode'] for g in groups];gaps=[b['first_decode']-a['last_decode'] for a,b in zip(groups,groups[1:])]
    tail_span=groups[-1]['last_decode']-groups[0]['first_decode'];assert abs(sum(spans)+sum(gaps)-tail_span)<1e-5
    intervals=[b[0]-a[0] for a,b in zip(rec,rec[1:]) if b[1]==a[1]=='D']
    return dict(wall_s=data['committed_wall_s'],from_first_decode_to_last_decode_s=tail_span,within_decode_runs_s=sum(spans),
                across_prefills_s=sum(gaps),uncovered_wall_minus_scheduler_span_s=data['committed_wall_s']-tail_span,
                same_run_intervals=len(intervals),median_consecutive_decode_ms=statistics.median(intervals)*1000,
                decode_spans_s=spans,between_decode_runs_s=gaps,groups=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--collect-from',type=Path);args=p.parse_args()
    if args.collect_from:collect(args.collect_from,args.output)
    result={f.name.split('.')[0]:analyze(json.loads(gzip.decompress(f.read_bytes()))) for f in sorted(args.output.glob('graph-*.json.gz'))};assert len(result)==3
    print(json.dumps(dict(arms=result,scope='Docker receipt timestamps of SGLang scheduler batch result reports. A decode run is contiguous decoded batches; each gap includes intervening prompt admission, prefill and the boundary decode. The first prefill and client tail lie outside the scheduler span. One independent service per arm; no operator-level attribution.'),indent=2))
