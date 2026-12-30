"""Compare steady C8 decode reporting intervals after the first measured request burst."""
import datetime
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path


def analyze(run):
    cell=run/'cells/1024-128-c8'; meta=json.loads((cell/'manifest.json').read_bytes()); raw=subprocess.check_output(['sudo','-n','docker','logs','--timestamps',meta['container']],stderr=subprocess.STDOUT).decode(); batch=re.compile(r'\] (Prefill|Decode) batch,')
    timed=[line.split(' ',1) for line in raw.splitlines() if batch.search(line)]; window=[line for line in (cell/'server-window.log').read_text().splitlines() if batch.search(line)]
    messages=[s for _,s in timed]; i,=[i for i,s in enumerate(messages) if s==window[0] and messages[i:i+len(window)]==window]; groups=[];active=None;previous=None
    for stamp,msg in timed[i:i+len(window)]:
        ts=datetime.datetime.fromisoformat(stamp.replace('Z','+00:00')).timestamp()
        if 'Prefill batch,' in msg:
            previous=None;continue
        assert '#running-req: 8,' in msg;mode,=re.findall(r'npu graph: (True|False)',msg)
        if previous is None:
            active=dict(start=ts,end=ts,steps=0,intervals_ms=[],mode=mode);groups.append(active)
        else:
            assert mode==active['mode'] and ts>=previous;active['intervals_ms'].append(1000*(ts-previous))
        active['steps']+=1;active['end']=ts;previous=ts
    assert len(groups)==5 and all(127<=g['steps']<=128 for g in groups); vals=[v for g in groups[1:] for v in g['intervals_ms']]
    return dict(container=meta['container'],remaining_steps=sum(g['steps'] for g in groups[1:]),remaining_intervals=len(vals),p50_ms=statistics.median(vals),p95_ms=statistics.quantiles(vals,n=100,method='inclusive')[94],groups=[{k:v for k,v in g.items() if k!='intervals_ms'}|dict(p50_ms=statistics.median(g['intervals_ms'])) for g in groups],scope='Docker receipt timing, five contiguous C8 decode bursts. Excludes each admission gap and the entire first burst. No operator or G3 claim.')

if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
