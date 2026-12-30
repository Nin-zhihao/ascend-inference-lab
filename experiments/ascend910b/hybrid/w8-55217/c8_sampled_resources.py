"""Join existing host-clock sampler only to the independently logged active service interval."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re

BOARD=r'\|\s*0\s*\|\s*0000:[^|]+\|[^|]*?\s(\d+)\s*/\s*65536\s*\|'

def audit(root):
    log=(root/'server-window.log').read_text(); ticks=re.findall(r'^\[([\d-]+ [\d:]+)\] (?:Prefill|Decode) batch',log,re.M)
    # Model containers log in UTC. Ignore edge seconds and any sample straddling a boundary.
    start,end=[dt.datetime.fromisoformat(t).replace(tzinfo=dt.timezone.utc).timestamp() for t in (ticks[0],ticks[-1])]
    text=(root/'memory-samples.txt').read_text(); marks=list(re.finditer(r'^(\d{4}-\d\d-\d\dT\S+)\s*$',text,re.M));rows=[]
    for i,j in zip(marks,marks[1:]):
        a,b=[dt.datetime.fromisoformat(m[1].replace(',','.')).timestamp() for m in (i,j)]
        if a<start+1 or b>end or not 0<b-a<=10:continue
        block=text[i.end():j.start()]; ids=re.findall(r'^(\d+)\s+(\d+)\s+\S+',block,re.M); board=re.findall(BOARD,block)
        assert len(board)==1 and ids and len(set(k for k,v in ids))==len(ids)
        rows.append((int(board[0]),sum(int(v) for _,v in ids)*1024))
    assert len(rows)>=3
    return dict(observed_samples=len(rows),observed_board_peak_MiB=max(v for v,r in rows),idle_board_MiB=int(re.search(BOARD,(root/'npu-before.txt').read_text())[1]),observed_sum_RSS_peak_GiB=max(r for v,r in rows)/2**30,meaning='Whole-card HBM includes fixed KV/GDN and runtime. Peak sampled sum of process RSS includes multiply mapped shared pages. Neither is the G2 net calculation or cgroup usage.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('paths',nargs='+',type=Path);print(json.dumps({p.name:audit(p) for p in parser.parse_args().paths},indent=2))
