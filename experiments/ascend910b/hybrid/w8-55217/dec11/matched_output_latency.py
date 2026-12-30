"""Compare response latencies for fixed prompts whose complete generated streams match B0."""
import json
import statistics
import sys
from pathlib import Path


def effect(root):
    summary=json.loads((root/'gather-graph.SVViTe/summary.json').read_bytes());arms={};shas=set()
    for arm in summary['arms']:
        p=root/arm['run']/'cells/1024-128-c8';m=json.loads((p/'manifest.json').read_bytes());shas.add((m['population_sha'],m['client_sha']));rs=[json.loads(s) for s in (p/'requests.jsonl').read_bytes().splitlines()];assert len(rs)==40 and all(r['ok'] and r['received']==128 for r in rs);arms[arm['role']]={r['seq']:r for r in rs}
    assert len(shas)==1
    def feature(r):
        events=r['events'];return dict(ttft=r['ttft'],first_to_last=events[-1][0]-events[0][0],e2e=r['e2e'])
    out={};base=arms['graph-base']
    for tag,arm in arms.items():
        if arm is base:continue
        out[tag]={}
        for start,label in ((0,'all'),(8,'after_first_eight')):
            keys=[i for i in range(start,40) if base[i]['ids_sha256']==arm[i]['ids_sha256']];assert keys
            rows=[dict(seq=i,b0=feature(base[i]),candidate=feature(arm[i])) for i in keys]
            stats={k:dict(median_b0_s=statistics.median(r['b0'][k] for r in rows),median_candidate_s=statistics.median(r['candidate'][k] for r in rows),median_paired_delta_s=statistics.median(r['candidate'][k]-r['b0'][k] for r in rows),slower_count=sum(r['candidate'][k]>r['b0'][k] for r in rows)) for k in rows[0]['b0']}
            out[tag][label]=dict(count=len(keys),rows=rows,stats=stats)
    return dict(arms=out,population_and_client_sha=list(shas)[0],scope='Post hoc matched-output subset; shared prompt and all committed token IDs, independent service executions and scheduling still differ. Client latency only, not an independent formal cell or whole-service throughput estimate.')

if __name__=='__main__':print(json.dumps(effect(Path(sys.argv[1])),indent=2))
