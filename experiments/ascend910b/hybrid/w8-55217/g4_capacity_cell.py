"""G4: capacity cells under a fixed scheduler ceiling, including real decode and retraction evidence."""
import collections,concurrent.futures,datetime,hashlib,json,re,subprocess,sys,time,urllib.request
from pathlib import Path
from w8_service_cell import MANIFEST,send,observed,percentile

def measure(dataset,out,c,container):
    n=max(30,5*c);raw=(dataset/'manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==MANIFEST;spec=json.loads(raw);name='mixed-domain-8192.json';data=(dataset/name).read_bytes();assert hashlib.sha256(data).hexdigest()==spec['files'][name]['sha256'];inputs=json.loads(data)[:n];assert len(inputs)==n and all(len(r)==8192 for r in inputs) and len({tuple(r) for r in inputs})==n
    cfg=json.loads(subprocess.check_output(['sudo','-n','docker','inspect',container]))[0];cid=cfg['Id'];assert cfg['State']['Running'] and '--max-running-requests 32 ' in str(cfg['Config']['Cmd']) and '--disable-cuda-graph' in str(cfg['Config']['Cmd']) and '--enable-metrics' in str(cfg['Config']['Cmd']);out.mkdir(parents=True,exist_ok=False)
    def counters(tag):
        with urllib.request.urlopen('http://127.0.0.1:18082/metrics',timeout=30) as resp:text=resp.read().decode()
        (out/(tag+'.metrics')).write_text(text);return {k:float(v) for k,v in re.findall(r'^(sglang:num_retracted_requests_total(?:\{[^\n]*?\})?)\s+([0-9.eE+\-]+)(?:\s.*)?$',text,re.M)}
    pre=counters('before');start=datetime.datetime.now(datetime.timezone.utc).isoformat();rows=[]
    with concurrent.futures.ThreadPoolExecutor(c) as pool,(out/'requests.jsonl').open('x') as stream:
        for v in pool.map(send,((i,inputs[i],1024) for i in range(n))):rows.append(v);stream.write(json.dumps(v)+'\n');stream.flush()
    end=datetime.datetime.now(datetime.timezone.utc).isoformat();post=counters('after');assert set(pre)<=set(post) and all(v>=pre.get(k,0) for k,v in post.items());log=subprocess.check_output(['sudo','-n','docker','logs','--since',start,'--until',end,cid],stderr=subprocess.STDOUT).decode(errors='replace');(out/'server-window.log').write_text(log);obs=observed(log);assert obs['steps']>0 and obs['graph_steps']==0;ra=sum(post.values())-sum(pre.values());retract_log=sum(map(int,re.findall(r'#retracted_reqs: (\d+)',log)));good=[r for r in rows if r['ok'] and r['received']==1024];assert len(rows)==n and len(good)==n,'transport/length error: capacity unknown; do not score as a lower capacity';p95={k:percentile([v[k] for v in good],.95) for k in ('ttft','tpot_ms','e2e')};assert all(x>0 for x in p95.values());result=dict(c=c,image=cfg['Image'],container=cid,population_sha=hashlib.sha256(json.dumps(inputs,separators=(',',':')).encode()).hexdigest(),client_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),requests=n,actual=obs['decode_rows'],full=c in obs['decode_rows'],p95=p95,counter_series=[len(pre),len(post)],retractions_observed=max(ra,retract_log),retract_log=retract_log,counter_delta=ra,scope='8K input/1K committed outputs, eager with metrics. Priority scheduling disabled, positive retracts disqualify. Empty Prometheus counters corroborated by scheduler log. No formal throughput claim.')
    (out/'cell.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':measure(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
