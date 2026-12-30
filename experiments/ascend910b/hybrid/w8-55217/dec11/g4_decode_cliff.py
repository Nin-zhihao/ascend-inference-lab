"""Compare the first 40 paired inputs at two actual G4 batch sizes in one B0 worker."""
import collections,datetime,hashlib,json,re,statistics,sys,tarfile
from pathlib import Path


def cell(root,c,archive):
    with tarfile.open(root/archive) as ar:
        fetch=lambda f:ar.extractfile(f'capacity-scan-base.5hMev4/cells/8192-1024-c{c}/'+f).read()
        header=json.loads(fetch('cell.json'));rows=sorted(map(json.loads,fetch('requests.jsonl').splitlines()),key=lambda x:x['seq']);log=fetch('server-window.log').decode()
    assert len(rows)==header['requests']==5*c and header['full'] and not header['retractions_observed']
    assert [r['seq'] for r in rows]==list(range(len(rows))) and all(r['ok'] and r['received']==1024 for r in rows)
    modes=collections.Counter(re.findall(r'Decode batch, #running-req: (\d+).*?npu graph: (\w+).*?#queue-req: (\d+)',log));assert modes=={(str(c),'False','0'):5120}
    shapes=collections.Counter(re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+)',log));assert shapes=={('1','4096'):10*c}
    wall=max(r['end'] for r in rows)-min(r['start'] for r in rows);log_steps=[s for s in log.splitlines() if 'Decode batch' in s];groups=[];last=None
    for line in log.splitlines():
        if 'Prefill batch' in line:last=None
        if 'Decode batch' in line:
            if last is None:groups.append([])
            groups[-1].append(datetime.datetime.fromisoformat(line[1:20]).replace(tzinfo=datetime.timezone.utc).timestamp());last=True
    assert [len(g) for g in groups]==[1024]*5
    return rows,dict(container_id=header['container'],p95=header['p95'],observed_decode={str(c):5120},prefill_forwards=10*c,queued_at_every_decode=0,within_decode_span_s=[g[-1]-g[0] for g in groups],first_report_epoch=groups[0][0],last_report_epoch=groups[-1][-1],wall_s=wall,committed_tok_s=len(rows)*1024/wall)


def analyze(root):
    a,am=cell(root,8,'scan-c6-c8.tar.gz');b,bm=cell(root,12,'scan-c12.tar.gz');assert am['container_id']==bm['container_id'];pairs=[]
    for x,y in zip(a,b[:40],strict=True):
        assert x['seq']==y['seq'] and x['ids_sha256']==y['ids_sha256'];cmp={}
        for k,r in [('c8',x),('c12',y)]:
            es=r['events'];assert len(es)==1024 and all(n==1 for _,n in es);gaps=[(v[0]-u[0])*1000 for u,v in zip(es,es[1:])];cmp[k]=dict(ttft=r['ttft'],e2e=r['e2e'],stream_s=es[-1][0]-es[0][0],median_gap_ms=statistics.median(gaps),p95_gap_ms=statistics.quantiles(gaps,n=100,method='inclusive')[94])
        pairs.append(dict(seq=x['seq'],output_sha=x['ids_sha256'],**cmp))
    diff={k:dict(median_paired_delta=statistics.median(r['c12'][k]-r['c8'][k] for r in pairs),slower=sum(r['c12'][k]>r['c8'][k] for r in pairs)) for k in pairs[0]['c8']};return dict(c8=am,c12=bm,throughput_ratio=bm['committed_tok_s']/am['committed_tok_s'],paired=diff,pairs=pairs,scope='Same full-resident eager B0, first 40 prompts and all 1024 output IDs paired. C12 also served another 20 prompts. Per-request committed-output intervals and service logs rounded to seconds; no operator-level attribution. Same PID but sequential runs on a shared host.')

if __name__=='__main__':print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
