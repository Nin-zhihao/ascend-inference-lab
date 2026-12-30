"""Read the same-vLLM process ladder for each verified mode, retaining cold-start effects."""
import json, math, re, statistics, sys
from pathlib import Path
from g6_compare_modes import metric, COUNTERS


def inspect(p,mode,c):
    read=lambda f:json.loads(f.read_bytes()); d=p/f'c{c}';s=read(d/'summary.json');cfg=read(p/'container.json')[0]
    assert cfg['Image']=='sha256:83620f2513efb9de81ad65734d7e68449222e39da1e7604ee13197cf2a4ddcdc' and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and not cfg['State']['OOMKilled'];assert s['mode']==mode
    rows=sorted(map(json.loads,(d/'requests.jsonl').read_bytes().splitlines()),key=lambda x:x['seq']);n=max(30,5*c);assert [x['seq'] for x in rows]==list(range(n))
    stats={k:[] for k in ('ttft','tpot_ms','e2e')}
    for x in rows:
        assert x['ok'] and x['finish']=='length' and x['usage']['prompt_tokens']==1024 and x['received']==x['usage']['completion_tokens']==128
        ev=x['events']; assert sum(k for _,k in ev)==128 and all(k>0 for _,k in ev);ts=[x['start'],*[t for t,_ in ev],x['end']];assert sorted(ts)==ts and all(math.isfinite(t) for t in ts)
        for k,val in [('ttft',ts[1]-ts[0]),('tpot_ms',(ts[-2]-ts[1])*1000/127),('e2e',ts[-1]-ts[0])]:assert math.isclose(val,x[k],abs_tol=1e-6);stats[k].append(val)
    lo=min(x['start'] for x in rows);hi=max(x['end'] for x in rows);rate=n*128/(hi-lo);p95={k:statistics.quantiles(v,n=100,method='inclusive')[94] for k,v in stats.items()};assert math.isclose(rate,s['committed_tok_s']) and all(math.isclose(v,s['p95'][k]) for k,v in p95.items())
    samples=list(map(json.loads,(d/'samples.jsonl').read_bytes().splitlines()));actual=max(t['running'] for t in samples if t.get('running') is not None and lo<=t['start']<=t['end']<=hi);assert actual==s['peak_running']
    deltas={}
    for k,key in COUNTERS.items():
        v,w=[metric((d/f'{phase}.prom').read_text(),key) for phase in ('before','after')];deltas[k]=None if v is None or w is None else w-v
    assert deltas==s['speculative_counter_delta'];graph=mode!='eager';mtp=mode=='graph-mtp';wanted=c*(3 if mtp else 1);cmd=cfg['Config']['Cmd'];assert ('--enforce-eager' in cmd)==(not graph) and ('--speculative-config' in cmd)==mtp
    if graph:
        config=json.loads(cmd[cmd.index('--compilation-config')+1]);assert config['cudagraph_capture_sizes']==list(range(3,49,3) if mtp else range(1,17))
    log=re.sub(r'\x1b\[[;\d]*m','',(d/'server-window.log').read_text());buckets=[]
    for chunk in log.split('**CUDAGraph Stats:**')[2:]:
        for raw,padded,extra,dispatch,count in re.findall(r'\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\w.]+)\s*\|\s*(\d+)\s*\|',chunk):buckets.append(dict(raw=int(raw),padded=int(padded),extra=int(extra),dispatch=dispatch,count=int(count)))
    assert buckets==s['target_dispatch_buckets'];full=sum(b['count'] for b in buckets if b['raw']==b['padded']==wanted and b['dispatch'].split('.')[-1]=='FULL')
    active=all(v is not None for v in deltas.values()) and deltas['drafts']>0 and 0<=deltas['accepted_tokens']<=deltas['draft_tokens']<=2*deltas['drafts'] and deltas['draft_tokens']>0
    verified=active if mtp else all(v in (None,0) for v in deltas.values());assert verified==s['draft_mode_verified'] and bool(full)==s['full_target_dispatch_seen']
    mount,=[m for m in cfg['Mounts'] if m['Destination']=='/model'];assert not mount['RW'];return dict(c=c,requests=n,rate=rate,p95=p95,mode=mode,actual=actual,expected_target_tokens=wanted,count_full_shape=full,speculative_delta=deltas,qualified=actual==c and verified and (not graph or full>0),source=mount['Source'],image=cfg['Image'],id=cfg['Id'],population=read(d/'inputs.json')['population_sha'],outputs=[x['ids_sha256'] for x in rows])


def compare(series):
    order=[l.split() for l in (series/'order').read_text().splitlines()];assert [a for a,_,_ in order][:2]==['eager','graph-only'];result={}
    for c in (4,8,16):
        arms=[]
        for mode,name,rc in order:
            p=series.parent/name
            if (p/f'c{c}/summary.json').is_file():arms.append(inspect(p,mode,c))
        assert len({(r['population'],r['source'],r['image']) for r in arms})==1 and len({r['id'] for r in arms})==len(arms)
        ref=arms[0];assert ref['mode']=='eager' and ref['qualified']; fast=max((a for a in arms if a['qualified']),key=lambda a:a['rate']);
        for arm in arms:
            arm['relative_to_eager']=arm['rate']/ref['rate'];arm['equal_to_eager']=sum(i==j for i,j in zip(arm['outputs'],ref['outputs'],strict=True))
        graph=next((a for a in arms if a['mode']=='graph-only'),None)
        for arm in arms:
            if graph is not None:
                arm['relative_to_graph_only']=arm['rate']/graph['rate']
                arm['equal_to_graph_only']=sum(i==j for i,j in zip(arm['outputs'],graph['outputs'],strict=True))
            delta=arm['speculative_delta'];arm['acceptance_fraction']=delta['accepted_tokens']/delta['draft_tokens'] if delta['draft_tokens'] else None
        for arm in arms:arm.pop('outputs')
        result[c]=dict(measured_modes=arms,fastest_qualified_here=fast['mode'])
    return dict(cells=result,source_order=order,scope='Same v0.23 image and W8 mount; one quick process per mode, 1K/128. FULL counts come from complete graph-stat flush windows, not a count of all forwards. Fastest among observed and qualified cells only.')

if __name__=='__main__':print(json.dumps(compare(Path(sys.argv[1])),indent=2))
