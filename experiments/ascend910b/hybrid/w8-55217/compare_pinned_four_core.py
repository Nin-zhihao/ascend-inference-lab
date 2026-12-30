"""Join frozen route identities across experiments. No causal speedup attribution."""
import argparse
import json
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser();p.add_argument('pinned',type=Path);p.add_argument('service',type=Path);a=p.parse_args();rows=[]
    for file in sorted((a.service/'measurements').glob('*.json')):
        h=json.loads(file.read_bytes()); page=json.loads((a.pinned/file.name).read_bytes());assert h['fixture_sha']==page['fixture_sha'] and h['placement_sha']==page['ranks_sha'] and h['unique_cold']==len(set(page['unique_cold']))==len(page['unique_cold']) and h['cold_routes']==page['cold_routes'] and h['rows']==page['c'] and page['hot_slots']==128
        pinned=page['timing']['P_pinned'];assert len(pinned['samples_us'])==100 and statistics.median(pinned['samples_us'])==pinned['p50_us'];hybrid=h['p50_us']['HH'];rows.append(dict(fixture=h['fixture_sha'],c=h['rows'],split=h['split'],cold=h['unique_cold'],pinned_us=pinned['p50_us'],service_H_us=hybrid,sync_us=h['p50_us']['PP']))
    assert len(rows)==len(set(r['fixture'] for r in rows))==60;groups={}
    for c in (8,16):
        for split in ('tune','heldout'):
            v=[r for r in rows if r['c']==c and r['split']==split];wins=[r for r in v if r['service_H_us']<r['pinned_us']];groups[f'{split}-C{c}']=dict(ordered_fixtures=len(v),four_core_faster_than_pinned=len(wins),sum_pinned_over_sum_hybrid=sum(r['pinned_us'] for r in v)/sum(r['service_H_us'] for r in v),winners=[r['fixture'] for r in wins])
    print(json.dumps(dict(groups=groups,rows=rows,scope='Separate runs matched on route, W8 data and initial placement. Direct pinned page-in replay vs packaged H1 dispatch. Different runtime paths, registration and instrumentation, not a paired same-service speedup or a policy-training input.'),indent=2))


if __name__=='__main__':main()
