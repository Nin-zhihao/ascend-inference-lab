"""从逐请求事件和前后指标差值重算有效吞吐、缓存来源和精度。"""
from pathlib import Path
import sys, json, re, statistics as st

def source(path):
    return {k:int(float(v)) for k,v in re.findall(r'vllm:prompt_tokens_by_source_total\{[^\n]*source="(\w+)"[^}]*\} (\S+)',path.read_text(encoding='utf-8'))}

def delta(a,b):
    x,y=source(a),source(b)
    return {k:y[k]-v for k,v in x.items()}

def accuracy(p,base):
    checks={}
    for f in sorted(p.glob('check-*.json')):
        d=delta(f.with_suffix('.before'),f.with_suffix('.after'))
        a=json.loads((base/('check-0-'+f.stem.split('-')[2]+'-restore.json')).read_text(encoding='utf-8'));b=json.loads(f.read_text(encoding='utf-8'))
        assert len(a)==len(b)==32 and [x['ref'] for x in a]==[x['ref'] for x in b]
        diff=[i for i,(x,y) in enumerate(zip(a,b)) if x['token']!=y['token']]
        scores=[abs(x['score']-y['score']) for x,y in zip(a,b) if x['score'] is not None and y['score'] is not None]
        checks[f.stem]=dict(cache=d,top1=32-len(diff),first_difference=diff[0] if diff else None,top10=st.mean(len(x['top'].keys()&y['top'].keys())/10 for x,y in zip(a,b)),max_score_delta=max(scores,default=None),comparable=len(scores))
    return checks

def diagnostic(p):
    trial=json.loads((p/'diagnostic.json').read_text(encoding='utf-8'))
    log=(p/'server.log').read_text(encoding='utf-8',errors='replace')
    reads=[json.loads(x) for x in re.findall(r'KVREAD (\{[^\n]+\})',log)]
    reads=[x for x in reads if trial['start']<=x['start']<=trial['end']]
    queries=[list(map(int,g)) for g in re.findall(r'KVLOOKUP (\d+) (\d+) (\d+) (\d+)',log) if trial['start']<=int(g[0])<=trial['end']]
    items=[v for r in reads for v in r['states']];times=[v[0] for v in items if v[0] is not None]
    return dict(lookup_batches=len(queries),lookup_keys=sum(g[2] for g in queries),get_batches=len(reads),keys=len(items),
                memory=sum(v[1] for v in items),only_disk=sum(v[2] and not v[1] for v in items),both=sum(v[1] and v[2] for v in items),
                only_disk_bytes=sum(v[3] for v in items if v[2] and not v[1]),paired=len(times),
                query_to_read_ms=[min(times),st.median(times),max(times)] if times else None,reads=reads)

def matched(p):
    checks={}
    for f in sorted(p.glob('matched-*-external.json')):
        group=f.stem.split('-')[1]
        rows={}
        checks[group]=result={}
        for kind in ('external','cold','local'):
            file=p/f'matched-{group}-{kind}.json'
            rows[kind]=json.loads(file.read_text(encoding='utf-8'))
            result[kind]=delta(file.with_suffix('.before'),file.with_suffix('.after'))
        for kind in ('cold','local'):
            a,b=rows['external'],rows[kind]
            assert len(a)==len(b)==32 and [x['ref'] for x in a]==[y['ref'] for y in b]
            result['vs_'+kind]=dict(top1=sum(x['token']==y['token'] for x,y in zip(a,b)),
                top10=st.mean(len(x['top'].keys()&y['top'].keys())/10 for x,y in zip(a,b)),
                max_score_delta=max((abs(x['score']-y['score']) for x,y in zip(a,b) if x['score'] is not None and y['score'] is not None),default=None))
    return checks

def disk_stats(log,d):
    # 原始指标文件的修改时间由服务器记录。打包回传时保留小数秒。
    from datetime import datetime, timezone
    start,end=[(d/f'follow-{k}.txt').stat().st_mtime for k in ('0','end')]
    if not 1<end-start<600:return {'timing':'unavailable'}
    def secs(t):
        date=datetime.fromtimestamp(start,timezone.utc).date()
        return datetime.fromisoformat(str(date)+'T'+t+'+00:00').timestamp()
    calls=[];counter=[];report=None
    for line in log.splitlines():
        t=re.match(r'[IWEF]\d{4} (\d+:\d+:\d+\.\d+)',line)
        if t and 'Client Metrics Report:' in line:report=secs(t[1])
        x=re.search(r'batch_get_into_offload_object_internal: (\d+)ms,.*key size: (\d+)',line)
        if t and x and start<=secs(t[1])<=end:calls.append([int(x[1]),int(x[2])])
        x=re.search('SSD Prefetch: complete=([0-9]+), failed=([0-9]+)',line)
        if x and report and start<=report<=end:counter.append([int(x[1]),int(x[2])])
    return dict(rpc_ms_keys=calls,rpc_ms_sum=sum(x[0] for x in calls),prefetch_observed=max(counter,default=None))

def summarize(p,goal):
    d=p/str(goal);rows=list(map(json.loads,(d/'requests.jsonl').read_text(encoding='utf-8').splitlines()))
    assert len(rows)==24 and all(r['id']==i%12 and len(r['ids'])==(128 if i<12 else goal) for i,r in enumerate(rows))
    start=min(x['start'] for x in rows);end=max(x['last'] for x in rows);gap=min(x['start'] for x in rows[12:])-max(x['last'] for x in rows[:12]);tokens=sum(len(r['ids']) for r in rows)
    result=dict(wall=end-start,settle_gap=gap,tok_s=tokens/(end-start),active_tok_s=tokens/(end-start-gap),errors=[(x['id'],x['phase']) for x in rows if not x['correct']])
    for phase in ['first','follow']:
        sub=[x for x in rows if x['phase']==phase];m=delta(d/f'{phase}-0.txt',d/f'{phase}-end.txt');assert sum(m.values())==12*(8320 if phase=='first' else 8576),m
        def queue(i):
            text=(d/f'{phase}-{i}.txt').read_text(encoding='utf-8')
            return float(re.search(r'vllm:request_queue_time_seconds_sum\{[^}]+\} (\S+)',text)[1])
        batches=[delta(d/f'{phase}-{i}.txt',d/f'{phase}-{j}.txt') for i,j in [(0,4),(4,8),(8,'end')]]
        v={'source':m,'source_batches':batches,'queue_ms':(queue('end')-queue(0))*1000/12};result[phase]=v
        for key in ['ttft','tpot','e2e']:
            vals=[1000*r[key] for r in sub];v[key]=st.mean(vals);v[key+'_median']=st.median(vals);v[key+'_batches']=[st.mean(vals[i:i+4]) for i in [0,4,8]]
    res=list(map(json.loads,(p/'resources.jsonl').read_text(encoding='utf-8').splitlines()));active=[x for x in res if start<=x['time']<=end]
    all_keys={r['key'] for r in rows}
    result['cross_session_codes']=[r['id'] for r in rows if any(code in r['text'] for code in all_keys-{r['key']})]
    result['first_code_leaks']=[r['id'] for r in rows[:12] if r['key'] in r['text']]
    result.update(hbm_mib=max(x['hbm'] for x in active),ram_gib=max(x['memory.current'] for x in active)/2**30,peak_gib=max(x['memory.peak'] for x in res)/2**30,swap=max(x['memory.swap.current'] for x in res))
    def io(r,k):return sum(map(int,re.findall(k+r'=(\d+)',r['io'])))
    a=max((x for x in res if x['time']<=min(r['start'] for r in rows[12:])),key=lambda x:x['time']);b=next((x for x in res if x['time']>=end),active[-1]);result.update(read_mib=(io(b,'rbytes')-io(a,'rbytes'))/2**20,device_read_mib=(int(b['nvme'].split()[2])-int(a['nvme'].split()[2]))/2048,write_mib=(io(b,'wbytes')-io(active[0],'wbytes'))/2**20)
    log=(p/'server.log').read_text(encoding='utf-8',errors='replace')
    result['follow_disk']=disk_stats(log,d)
    result['full_graph_4_steps_logged']=sum(map(int,re.findall(r'\| 4 +\| 4 +\| 0 +\| FULL +\| (\d+) +\|',log)))
    result['put_errors_total']=sum(map(int,re.findall('Failed to put (\\d+) keys',log)))
    result['offload_rpc_ms_total']=[int(x) for x in re.findall(r'batch_get_into_offload_object_internal: (\d+)ms',log)]
    return result

if __name__=='__main__':
    paths=[Path(x) for x in sys.argv[1:]];result={}
    for p in paths:
        result[p.name]=entry={'accuracy':accuracy(p,paths[0]),'matched':matched(p)}
        if (p/'diagnostic.json').exists():entry['diagnostic']=diagnostic(p)
        for goal in [128,1024]:
            if (p/str(goal)/'follow-end.txt').exists():
                v=entry[str(goal)]=summarize(p,goal);print(p.name,goal,*(round(v['follow'][k],2) for k in ('ttft','tpot','e2e')),round(v['tok_s'],2),v['follow']['source'],round(v['read_mib'],2),v['errors'])
    Path('summary.json').write_text(json.dumps(result,indent=2))
