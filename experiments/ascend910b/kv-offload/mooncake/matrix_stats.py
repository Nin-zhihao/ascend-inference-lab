"""按实际计时窗口重算矩阵指标，旧数据通过相同算法离线回放。"""
import json
import math
import re
import statistics as st
from pathlib import Path
from analyze import delta
from joint_summary import phase_stats


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]


def metrics(rows):
    vals={}
    for k in ['ttft','tpot','e2e']:
        seq=sorted(x[k]*1000 for x in rows)
        vals[k]=st.mean(seq)
        vals[k+'_median']=st.median(seq)
        vals[k+'_p95']=seq[math.ceil(.95*len(seq))-1]
    return vals


def window(rows):
    return min(x['start'] for x in rows),max(x['last'] for x in rows)


def overlap(rows):
    events=sorted((r[key],v) for r in rows for key,v in [('first',1),('last',-1)])
    active=peak=0
    for _,change in events:
        active+=change
        peak=max(peak,active)
    return peak


def group_stats(path,c):
    rows=lines(path/'requests.jsonl')
    phases=['cold'] if c['scenario']=='S1' else ['first','follow']
    n=c['sessions']
    assert len(rows)==n*len(phases) and not any(x.get('failure') for x in rows)
    report={}
    for name in phases:
        group=[x for x in rows if x['phase']==name]
        first=name=='first'
        width=c['first' if first else 'follow']
        assert len({x['id'] for x in group})==len(group)==n
        assert all(len(x['ids'])==(128 if first else c['output']) for x in group)
        inp=c['tokens']-(256 if first else 0)
        files=[path/f'{name}-{i}.txt' for i in range(0,n,width)]+[path/f'{name}-end.txt']
        def queue(f):
            return sum(float(x) for x in re.findall(r'^vllm:request_queue_time_seconds_sum\{[^}]+\} (\S+)',f.read_text(),re.M))
        start,end=window(group)
        counters=phase_stats(path,name,'M' in c['arm'])
        report[name]=dict(**metrics(group),**counters,start=start,end=end,elapsed=end-start,
                          queue_ms=(queue(files[-1])-queue(files[0]))*1000/n,
                          source=delta(files[0],files[-1]),batches=[])
        for j,(a,b) in enumerate(zip(files,files[1:])):
            batch=group[j*width:(j+1)*width]
            source=delta(a,b)
            if sum(source.values())!=len(batch)*inp:raise ValueError((name,j,source,'输入计数不一致'))
            report[name]['batches'].append(dict(**metrics(batch),source=source,stream_peak=overlap(batch)))
    start,end=window(rows)
    return dict(phases=report,wall=end-start,gap=0 if len(phases)==1 else report['follow']['start']-report['first']['end'],
                total=sum(len(x['ids']) for x in rows)),rows[-n:],[(x['phase'],x['id']) for x in rows if not x['correct'] or x.get('other_codes')]


def summarize(out):
    c=json.loads((out/'cell.json').read_text())
    groups=[];queries=[];errors=[];spans=[];eligible=0
    for i in range(c['groups']):
        folder=out/f'group-{i}'
        g,q,e=group_stats(folder,c)
        if c['scenario']!='S1':
            common=json.loads((folder/'common.json').read_text())
            eligible+=sum(c['tokens']-256+v for v in common.values())
        groups.append(g);queries+=q;errors+=e;spans.append(window(q))
    log=(out/'server.log').read_text(encoding='utf8',errors='replace')
    hits={m[1]:int(m[2]) for m in re.finditer(r'Reqid: (.*?), Total tokens \d+, kvpool hit tokens: \d+, need to load: (\d+)',log)}
    counts=[next((v for k,v in hits.items() if k==r.get('request_id') or k.startswith(str(r.get('request_id'))+'-')),0) for r in queries]
    stats=[g['phases']['cold' if c['scenario']=='S1' else 'follow'] for g in groups]
    def total(k):return sum(r[k] for r in stats)
    usage={k:sum(r['source'].get(k,0) for r in stats) for k in ('local_compute','external_kv_transfer','local_cache_hit')}
    full=c['follow']*(3 if 'M' in c['arm'] else 1)
    steps=sum(int(x) for x in re.findall(rf'\| {full} +\| {full} +\| 0 +\| FULL +\| (\d+) +\|',log))
    res=lines(out/'resources.jsonl')
    start=spans[0][1]-groups[0]['wall'];end=spans[-1][1]
    active=[x for x in res if start<=x['time']<=end]
    running=[x for x in lines(out/'running.jsonl') if any(a<=x['time']<=b for a,b in spans)]
    def io_delta(r):
        v=0
        for a,b in spans:
            before=max((x for x in res if x['time']<=a),key=lambda x:x['time'])
            after=next(x for x in res if x['time']>=b)
            v+=r(after)-r(before)
        return v/2**20
    disk=out/'disk.jsonl'
    wall=sum(g['wall'] for g in groups);gap=sum(g['gap'] for g in groups);tokens=sum(g['total'] for g in groups)
    result=dict(**c,run=out.name,**metrics(queries),**usage,errors=errors,n=len(queries),
        throughput=len(queries)*c['output']/total('elapsed'),overall=tokens/wall,active_tps=tokens/(wall-gap),
        queue_ms=total('queue_ms')/len(stats),preemptions=total('preemptions'),
        reuse=(usage['external_kv_transfer']+usage['local_cache_hit'])/eligible if eligible else None,
        restored=sum(x>0 for x in counts) if sum(counts)==usage['external_kv_transfer'] else None,
        acceptance=total('accepted')/total('proposed') if 'M' in c['arm'] else None,
        acl='ACL graph replay is active' in log,full_steps=steps,
        stream_peak=min(b['stream_peak'] for r in stats for b in r['batches']),
        running_peak=max((r.get('running',0) for r in running),default=0),waiting_peak=max((r.get('waiting',0) for r in running),default=0),
        hbm=max(x['hbm'] for x in active)/1024,ram=max(x['memory.current'] for x in active)/2**30,
        anon=max(x['anon'] for x in active)/2**30,file=max(x['file'] for x in active)/2**30,
        swap=max(x['memory.swap.current'] for x in res),disk_gib=max(x[1] for x in lines(disk))/2**30 if disk.exists() else 0,
        read_mib=io_delta(lambda x:sum(map(int,re.findall(r'rbytes=(\d+)',x['io'])))),nvme_mib=io_delta(lambda x:int(x['nvme'].split()[2])*512),
        write_errors=sum(map(int,re.findall(r'Failed to put (\d+) keys',log))))
    if any(marker in log for marker in ('Failed to load blocks','KV load failed for hybrid request','SSD read failed for key','BUFFER_OVERFLOW')):
        result.update(performance_valid=False,invalid_reason='外部缓存读取失败，不能按调度命中数认定恢复成功',restored=None,reuse=None)
    result['target_seen']=bool(steps and result['stream_peak']>=c['follow'] and result['running_peak']>=c['follow'] and not result['preemptions'])
    if len(active)>1 and 'host_cpu' in active[0]:
        ticks=[b-a for a,b in zip(active[0]['host_cpu'],active[-1]['host_cpu'])]
        used=32*(1-sum(ticks[3:5])/sum(ticks))
        own=(active[-1]['container_us']-active[0]['container_us'])/1e6/(active[-1]['time']-active[0]['time'])
        result.update(host_busy_cores=used,external_cores=used-own)
    if (out/'quality.json').exists():
        checks=json.loads((out/'quality.json').read_text())
        result['quality_ok']=len(checks)==3 and all(x['correct'] and x['external']['external_kv_transfer']>0 and
             x['cold']['local_compute']>=c['tokens'] and x['top1']==32 for x in checks)
        result['probe_top1']=[x['top1'] for x in checks]
    result['offload_rpc_ms']=list(map(int,re.findall(r'batch_get_into_offload_object_internal: (\d+)ms',log)))
    result['prefetch_max']=max(map(int,re.findall(r'SSD Prefetch: complete=(\d+)',log)),default=0)
    result['graph_sizes']=sorted(set(map(int,re.findall(r'\| (\d+) +\| \1 +\| 0 +\| FULL +\|',log))))
    (out/'groups.json').write_text(json.dumps(groups,indent=2))
    return result
