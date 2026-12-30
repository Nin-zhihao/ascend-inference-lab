"""Restrict host contention statistics to whole sampling intervals inside scheduler windows."""
import datetime
import gzip
import hashlib
import json
import sys
from pathlib import Path


def read_arm(root, phase_file):
    raw=json.loads(gzip.decompress(phase_file.read_bytes()));run=root/raw['run'];source=run/'host-cpu-intervals.jsonl'
    stamps=[datetime.datetime.fromisoformat(s.split(' ',1)[0].replace('Z','+00:00')).timestamp() for s in raw['logs']]
    assert stamps==sorted(stamps);start,end=stamps[0],stamps[-1]
    intervals=[json.loads(s) for s in source.read_bytes().splitlines()];inside=[i for i in intervals if start<=i['start']<i['end']<=end]
    overlaps=[i for i in intervals if i['end']>start and i['start']<end]
    assert overlaps and overlaps[0]['start']<=start and overlaps[-1]['end']>=end
    def enclosing(i):return dict(relative_start_s=i['start']-start,relative_end_s=i['end']-start,
        busy=i['busy']['cpu'],pid1869_cores=next((e['cores'] for e in i['top_external'] if e['pid']==1869),None))
    if not inside:
        return dict(role=raw['role'],run=run.name,cpu_sha=hashlib.sha256(source.read_bytes()).hexdigest(),scheduler_window_s=end-start,
                    samples=0,covered_fraction=0,host_busy=None,external_pid1869_cores=None,enclosing_intervals=list(map(enclosing,overlaps)))
    assert all(a['end']<=b['start'] for a,b in zip(inside,inside[1:]));duration=sum(i['span_s'] for i in inside)
    fingerprints={(e['pid'],e['start_ticks'],e['cgroup']) for i in inside for e in i['top_external'] if e['pid']==1869};assert len(fingerprints)==1
    for i in inside:assert any(e['pid']==1869 for e in i['top_external']) and .98< (i['end']-i['start'])/i['span_s'] <1.02
    def weight(fn):return sum(i['span_s']*fn(i) for i in inside)/duration
    return dict(role=raw['role'],run=run.name,cpu_sha=hashlib.sha256(source.read_bytes()).hexdigest(),scheduler_window_s=end-start,
                samples=len(inside),covered_s=duration,covered_fraction=duration/(end-start),host_busy=weight(lambda i:i['busy']['cpu']),
                external_pid1869_cores=weight(lambda i:next(e['cores'] for e in i['top_external'] if e['pid']==1869)),external_id=next(iter(fingerprints)),
                source_intervals=[dict(start=i['start'],end=i['end'],span=i['span_s'],busy=i['busy']['cpu'],pid1869_cores=next(e['cores'] for e in i['top_external'] if e['pid']==1869)) for i in inside])


if __name__=='__main__':
    root=Path(sys.argv[1]);folder=root/'scheduler-phases.Hudr4d'; arms=[read_arm(root,p) for p in sorted(folder.glob('graph-*.json.gz'))];assert len(arms)==3
    print(json.dumps(dict(arms=arms,scope='Whole approximately 10-second host sampling intervals within the first and last timestamped batch reports. Weighted by actual duration, excludes boundaries. A logical core is one CPU second per wall second; coverage and hardware utilization are observations and are not used to correct tok/s.'),indent=2))
