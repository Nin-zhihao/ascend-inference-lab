"""Audit actual vLLM token streams and compare to the same W8 frozen SGLang inputs."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from audit_service_stream import audit as audit_sglang
from g6_compare_modes import metric, COUNTERS


def audit(vrun, brun):
    read=lambda f:json.loads(f.read_bytes());vinfo=read(vrun/'container.json')[0];binfo=read(brun/'container.json')[0]
    for info in (vinfo,binfo):assert not info['State']['OOMKilled'] and info['HostConfig']['Memory']==info['HostConfig']['MemorySwap']==48*2**30
    def mount(info):
        row,=[m for m in info['Mounts'] if m['Destination']=='/model'];assert not row['RW'];return row['Source']
    assert mount(vinfo)==mount(binfo) and '--enforce-eager' in vinfo['Config']['Cmd'] and '--disable-cuda-graph' in binfo['Config']['Cmd'][-1] and vinfo['Image'].startswith('sha256:83620f2513ef') and binfo['Image'].startswith('sha256:9bb457f08c8f')
    comparisons=[]
    for c in (4,8,16):
        v=vrun/f'c{c}';b=brun/f'cells/1024-128-c{c}';bdata=audit_sglang(b,binfo,graph=False);s=read(v/'summary.json');pop=read(v/'inputs.json');assert bdata['seal'][:2]==(pop['population_sha'],pop['input_sha'])
        rows=sorted([json.loads(l) for l in (v/'requests.jsonl').read_bytes().splitlines()],key=lambda r:r['seq']);n=max(30,5*c);assert [r['seq'] for r in rows]==list(range(n));lat={k:[] for k in ('ttft','tpot_ms','e2e')}
        for r in rows:
            assert r['ok'] and r['finish']=='length' and r['received']==r['usage']['completion_tokens']==128 and r['usage']['prompt_tokens']==1024
            times=[t for t,k in r['events']];assert all(k>0 for t,k in r['events']) and sum(k for t,k in r['events'])==128;assert r['start']<=times[0]<=times[-1]<=r['end'] and times==sorted(times)
            for k,value in [('ttft',times[0]-r['start']),('tpot_ms',(times[-1]-times[0])*1000/127),('e2e',r['end']-r['start'])]:assert math.isclose(r[k],value,abs_tol=1e-6);lat[k].append(value)
        lo=min(r['start'] for r in rows);hi=max(r['end'] for r in rows);rate=n*128/(hi-lo);assert math.isclose(s['committed_tok_s'],rate)
        p95={k:statistics.quantiles(vs,n=100,method='inclusive')[94] for k,vs in lat.items()};assert all(math.isclose(x,s['p95'][k]) for k,x in p95.items());samples=[json.loads(l) for l in (v/'samples.jsonl').read_bytes().splitlines()];assert max(m['running'] for m in samples if m.get('running') is not None and lo<=m['start']<=m['end']<=hi)==c
        for k,name in COUNTERS.items():
            first,last=(metric((v/(part+'.prom')).read_text(),name) for part in ('before','after'));delta=None if first is None or last is None else last-first;assert delta==s['speculative_counter_delta'][k] and delta in (None,0)
        assert s['mode']=='eager' and s['draft_mode_verified'] and not s['full_target_dispatch_seen']; br=bdata['committed_tok_s'];comparisons.append(dict(c=c,requests=n,vllm_rate=rate,sglang_B0_rate=br,vllm_over_B0=rate/br,vllm_p95=p95,sglang_p95=bdata['p95'],p95_vllm_over_B0={k:x/bdata['p95'][k] for k,x in p95.items()},identical_sequences=sum(row['ids_sha256']==dig for row,dig in zip(rows,bdata['outputs'],strict=True)),population=pop['population_sha']))
    return dict(vllm_image=vinfo['Image'],sglang_image=binfo['Image'],model_mount=mount(vinfo),rows=comparisons,scope='One historical SGLang B0 eager process and one vLLM-Ascend 0.23.0.post1 eager process on canonical W8. Same client inputs, concurrency, host, single card, 48 GiB no swap. Engine KV pool/graph policy and start times differ; not an equal physical KV capacity claim or v0.30 result.')

if __name__=='__main__': print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
