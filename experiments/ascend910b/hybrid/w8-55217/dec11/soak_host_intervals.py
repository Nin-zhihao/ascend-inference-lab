"""Supplement G5 with aligned host PSS, cgroup and post-forward allocator intervals."""
import datetime
import json
import statistics
import sys
import time
from pathlib import Path


def analyze(run,partial=False):
    def rows(name):return list(map(json.loads,(run/name).read_bytes().splitlines()))
    if partial:
        start=(run/'stability-active').stat().st_mtime;end=time.time()
    else:
        window=json.loads((run/'soak-window.json').read_bytes());start,end=window['start'],window['end']
    def series(name,key):return [r for r in rows(name) if start<=r[key]<=end]
    cg=series('cgroup.jsonl','time');proc=series('process-memory.jsonl','time');dev=series('stability-allocator.jsonl','epoch');req=rows('soak-requests.jsonl');assert min(len(cg),len(proc),len(dev))>0 and all(r['ok'] and r['received']==32 for r in req)
    minimum={'cgroup':cg,'process':proc,'device':dev};out={}
    for minute in range(int((end-start)//600)):
        lo=start+600*minute;hi=lo+600;vs={}
        for k,values in minimum.items():
            field='epoch' if k=='device' else 'time';samples=[r for r in values if lo<=r[field]<hi];assert samples
            keys={'cgroup':('anon','file','unevictable','memory.current','memory.swap.current','host_available_kib'),'process':('Rss','Pss','Pss_Anon','Pss_File','Locked','VmLck'),'device':('current_reserved','current_pinned','bank_bytes')}[k]
            vs[k]={'count':len(samples),'max_gap_seconds':max([samples[0][field]-lo,hi-samples[-1][field]]+[y[field]-x[field] for x,y in zip(samples,samples[1:])]),'metrics':{n:dict(min=min(v[n] for v in samples),median=statistics.median(v[n] for v in samples),max=max(v[n] for v in samples)) for n in keys}}
        out[minute]=vs
    regs={r['bank_signature'] for r in dev};return dict(partial=partial,window_start_epoch=start,seconds=end-start,completed_requests=len(req),ten_minute_bins=out,registered_bank_signatures=len(regs),registered_bytes=sorted({r['bank_bytes'] for r in dev}),peak_cgroup_bytes=max(r['memory.current'] for r in cg),peak_pss_bytes=max(r['Pss'] for r in proc),minimum_available_gib=min(r['host_available_kib'] for r in cg)/2**20,max_swap_bytes=max(r['memory.swap.current'] for r in cg),scope='Process values are sampled sums across cgroup processes: RSS can count shared mappings more than once; PSS is apportioned. Metrics use bytes except host_available_kib. Ten-minute bins include completed windows only. This report is descriptive; the full protocol, successful shutdown and restored card are checked by the G5 gate separately.')

if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1]),'--partial' in sys.argv[2:]),indent=2))
