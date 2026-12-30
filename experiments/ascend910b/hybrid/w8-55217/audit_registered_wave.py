"""Summarize paired speed and dispersion without attributing the wall time to DMA alone."""
import argparse
import json
from pathlib import Path
import statistics


def audit(p):
    r=json.loads(p.read_bytes());a,b=[r['timing'][k]['samples_us'] for k in ('sync','bulk')]
    assert len(a)==len(b)==r['samples']==100 and all(t>0 for t in a+b)
    assert r['warmups']==10 and r['exact_all'] and r['physical_all_fields'] and r['experts']*3164160==r['transferred_per_arm_bytes']
    return dict(paired_wins=sum(x>y for x,y in zip(a,b)),pairs=len(a),planned_calls=r['planned_copy_submissions'],
                bytes_each=r['transferred_per_arm_bytes'],median_paired_ratio=statistics.median(x/y for x,y in zip(a,b)),ratio_of_medians=statistics.median(a)/statistics.median(b),
                arms={k:dict(p50_ms=statistics.median(ts)/1000,p95_ms=statistics.quantiles(ts,n=100,method='inclusive')[94]/1000,min_ms=min(ts)/1000,max_ms=max(ts)/1000,first_half_median_ms=statistics.median(ts[:50])/1000,second_half_median_ms=statistics.median(ts[50:])/1000) for k,ts in [('sync',a),('bulk',b)]},scope='Single real layer 10, fixed 1024-token prefill, full MoE call with synchronization. Copy counts are derived from active physical spans; no claim of isolated link rate or service speed.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);print(json.dumps(audit(p.parse_args().raw),indent=2))
