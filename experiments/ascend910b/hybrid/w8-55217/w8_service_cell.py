"""Closed-loop SGLang cell: count committed IDs, including tokens with no printable text."""
import argparse,collections,concurrent.futures,datetime,hashlib,json,math,os,re,statistics,subprocess,time,urllib.request
from pathlib import Path

MANIFEST='9c29c6eaf19e2bb92b9f248f5a9e1b1d8a07671c12174b75691d3d9f521dd2c5'
def percentile(x,q):
    x=sorted(x);a=(len(x)-1)*q;i=int(a);return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(a-i)
def consume(lines,row,prompt,goal,clock=time.monotonic):
    usage={};ids=[];events=[];finish=None;done=False
    for line in lines:
        if not line.startswith(b'data:'):continue
        msg=line[5:].strip();now=clock()
        if msg==b'[DONE]':done=True;break
        event=json.loads(msg)
        if event.get('error'):raise ValueError(event['error'])
        usage=event.get('usage') or usage
        for c in event.get('choices',[]):
            if c['index']!=0:raise ValueError('not a single completion')
            tok=c.get('token_ids') or []
            if not all(type(v) is int and v>=0 for v in tok):raise ValueError('invalid committed IDs')
            if tok:ids.extend(tok);events.append((now,len(tok)))
            if c.get('prompt_token_ids') is not None and c['prompt_token_ids']!=prompt:raise ValueError('prompt IDs differ')
            if c.get('finish_reason'):finish=c['finish_reason']
    row.update(events=events,usage=usage,finish=finish,ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),received=len(ids))
    if not (done and finish=='length' and len(ids)==goal==usage.get('completion_tokens') and len(prompt)==usage.get('prompt_tokens')):raise ValueError('incomplete token stream')
    row.update(ttft=events[0][0]-row['start'],tpot_ms=(events[-1][0]-events[0][0])*1000/(goal-1));return row

def send(job):
    seq,prompt,goal=job;row=dict(seq=seq,start=time.monotonic(),ok=False)
    try:
        body=dict(model='/model',prompt=prompt,max_tokens=goal,temperature=0,seed=42,ignore_eos=True,stream=True,return_token_ids=True,stream_options=dict(include_usage=True));req=urllib.request.Request('http://127.0.0.1:18082/v1/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=1800) as resp: consume(resp,row,prompt,goal)
        row['ok']=True
    except Exception as exc:row['error']=repr(exc)
    row['end']=time.monotonic();row['e2e']=row['end']-row['start'];return row

def observed(log):
    matches=re.findall(r'Decode batch, #running-req: (\d+).*?npu graph: (True|False).*?#queue-req: (\d+)',log)
    return dict(steps=len(matches),decode_rows=dict(collections.Counter(int(r) for r,_,_ in matches)),graph_steps=sum(g=='True' for _,g,_ in matches),max_queue=max((int(n) for _,_,n in matches),default=None))

QUICK={(256,256):(1,4),(1024,128):(1,4,8,16),(4096,256):(4,8,16),(8192,1024):(8,16),(16384,1024):(8,16)}

def population(root,spec,domain,length,c,quick_output):
    if quick_output is None:
        cell,=[b for b in spec['cells'] if b['concurrency']==c and b['input_tokens']==length]; source_length=length;scope='formal'
    else:
        if c not in QUICK.get((length,quick_output),()):raise ValueError('unsupported screen cell')
        source_length=max(1024,length);scope='quick';cell=dict(concurrency=c,input_tokens=length,requests=max(30,5*c),output_tokens=quick_output)
    name=f'{domain}-{source_length}.json';raw=(root/name).read_bytes();src=hashlib.sha256(raw).hexdigest();assert src==spec['files'][name]['sha256'];inputs=json.loads(raw);n=cell['requests'];assert len(inputs)>=n and all(len(v)==source_length for v in inputs[:n]);prompts=[v[:length] for v in inputs[:n]]; assert len({tuple(v) for v in prompts})==n,'request prefixes collide';return cell,prompts,dict(scope=scope,input_file=name,input_sha=src,population_sha=hashlib.sha256(json.dumps(prompts,separators=(',',':')).encode()).hexdigest())

def steady(rows):
    # Middle 60% of client wall time, excluding the first committed ID of each
    # request. Count coalesced tokens and always retain wall-clock gaps.
    start=min(r['start'] for r in rows);end=max(r['end'] for r in rows);span=end-start;lo=start+.2*span;hi=end-.2*span
    n=sum(count-(i==0) for r in rows for i,(ts,count) in enumerate(r['events']) if lo<=ts<hi)
    return dict(boundary='middle 60% wall time, client-observed non-first committed IDs; includes prefill interference',tokens=n,seconds=hi-lo,tok_s=n/(hi-lo))

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('container');p.add_argument('length',type=int);p.add_argument('concurrency',type=int);p.add_argument('--domain',choices=['same-domain','mixed-domain'],required=True);p.add_argument('--quick-output',type=int);a=p.parse_args();raw=(a.root/'manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==MANIFEST;cell,inputs,pop=population(a.root,json.loads(raw),a.domain,a.length,a.concurrency,a.quick_output);n=cell['requests'];goal=cell['output_tokens'];a.out.mkdir(exist_ok=False,parents=True)
    info=json.loads(subprocess.check_output(['sudo','-n','docker','inspect',a.container]))[0];assert info['State']['Running'];cid=info['Id'];cmd=info['Config']['Cmd'];assert '--forward-hooks' not in str(cmd) and '--decode-log-interval' in str(cmd),'disable probe hooks and enable decode logging';assert '18082' in str(cmd);(a.out/'manifest.json').write_text(json.dumps(dict(cell=cell,source_sha=MANIFEST,**pop,container=cid,image=info['Image'],cmd=cmd,domain=a.domain,client_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2));start=datetime.datetime.now(datetime.timezone.utc).isoformat();rows=[]
    with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool,(a.out/'requests.jsonl').open('x') as f:
        for row in pool.map(send,((i,inputs[i],goal) for i in range(n))):rows.append(row);f.write(json.dumps(row)+'\n');f.flush()
    end=datetime.datetime.now(datetime.timezone.utc).isoformat();log=subprocess.check_output(['sudo','-n','docker','logs','--since',start,'--until',end,cid],stderr=subprocess.STDOUT).decode(errors='replace');(a.out/'server-window.log').write_text(log);obs=observed(log);ok=[r for r in rows if r['ok']];wall=max(r['end'] for r in rows)-min(r['start'] for r in rows);total=sum(r['received'] for r in ok);summary=dict(ok=len(ok),attempted=n,wall_s=wall,committed_tok_s=total/wall,steady_decode=steady(ok) if ok else None,observed=obs,p95={k:percentile([r[k] for r in ok],.95) for k in ['ttft','tpot_ms','e2e']} if ok else {},full_concurrency_seen=a.concurrency in obs['decode_rows']);(a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary));assert len(ok)==n and summary['full_concurrency_seen']
if __name__=='__main__':main()
