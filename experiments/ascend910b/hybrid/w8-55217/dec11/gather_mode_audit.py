"""Inspect one arm of the same-backend graph/eager comparison using original service data."""
import hashlib
import json
import shlex
from pathlib import Path
from audit_g4_capacity import runtime_pools
from audit_service_stream import audit


def scheduler_mix(run, data):
    """Match receipt-times to the exact measurement window; separate reported batch types."""
    import collections
    import datetime
    import re
    import statistics
    import subprocess
    cell = run/'cells/1024-128-c8'
    cid = json.loads((cell/'manifest.json').read_bytes())['container']
    log = subprocess.check_output(['sudo','-n','docker','logs','--timestamps',cid],stderr=subprocess.STDOUT).decode()
    def batch_lines(lines):return [s for s in lines.splitlines() if re.search(r'\] (?:Prefill|Decode) batch,',s)]
    raw = batch_lines(log); window=batch_lines((cell/'server-window.log').read_text()); messages=[r.split(' ',1)[1] for r in raw]
    matches=[i for i,line in enumerate(messages) if line==window[0] and messages[i:i+len(window)]==window]; assert len(matches)==1
    stamps=[]; kinds=[]; shapes=collections.Counter(); buckets=collections.defaultdict(list)
    for line in raw[matches[0]:matches[0]+len(window)]:
        stamp,msg=line.split(' ',1); stamps.append(datetime.datetime.fromisoformat(stamp.replace('Z','+00:00')).timestamp())
        if 'Prefill batch,' in msg:
            seq,tokens,cached=map(int,re.search(r'#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',msg).groups());assert cached==0
            kinds.append('P');shapes[(seq,tokens)]+=1
        else:
            kinds.append('D')
    assert sum(s*count for (s,t),count in shapes.items())==40 and sum(t*count for (s,t),count in shapes.items())==40960
    assert kinds[0]=='P' and kinds[-1]=='D' and kinds.count('D')==data['shape']['steps']
    for a,b,ka,kb in zip(stamps,stamps[1:],kinds,kinds[1:]):
        assert b>=a;buckets[ka+kb].append(b-a)
    return dict(prefill=[dict(requests=s,tokens=t,forwards=count) for (s,t),count in sorted(shapes.items())],intervals={k:dict(count=len(v),sum_s=sum(v),p50_ms=statistics.median(v)*1000) for k,v in buckets.items()},scheduler_span_s=stamps[-1]-stamps[0],window_sha=hashlib.sha256((cell/'server-window.log').read_bytes()).hexdigest(),scope='Intervals between Docker receipts, classified by the two bounding forward reports. No device kernel time attribution.')


def inspect_run(run, info, graph):
    cell = run/'cells/1024-128-c8'
    manifest = json.loads((cell/'manifest.json').read_bytes())
    assert manifest['scope']=='quick' and manifest['domain']=='mixed-domain'
    assert manifest['cell']==dict(concurrency=8,input_tokens=1024,output_tokens=128,requests=40)
    data = audit(cell, info, graph=graph)
    assert data['shape']['decode_rows'] == {8: data['shape']['steps']}
    pools = runtime_pools((run/'server.log').read_text())
    assert (pools['actual_total_tokens'], pools['mamba_slots'], pools['chunked_prefill_size']) == (517504,16,4096)
    mounts = {m['Destination']: (m['Source'],m['RW']) for m in info['Mounts'] if m['Destination'] in ('/model','/strata-slot-plan.json')}
    assert len(mounts)==2 and all(not rw for _,rw in mounts.values())
    env = dict(item.split('=',1) for item in info['Config']['Env'] if item.startswith('STRATA_'))
    assert env['STRATA_W8_PUBLISH_PREFILL']=='1' and env['STRATA_W8_GATHER_WAVE']=='1' and env['STRATA_W8_DEVICE_PAGER']=='1'
    cmd = shlex.split(info['Config']['Cmd'][-1]); switch = '--cuda-graph-bs-decode'
    if graph:
        start = cmd.index(switch); assert cmd[start:start+18] == [switch,*map(str,range(1,17)),'--disable-cuda-graph-padding']
        del cmd[start:start+18]
    else:
        cmd.remove('--disable-cuda-graph')
    assert not any('cuda-graph' in x for x in cmd)
    contract = dict(command=cmd,pools=pools,source_mounts=mounts,flags=env)
    sig=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    return dict(mode='graph' if graph else 'eager',pools=pools,contract=sig,input_and_client_seal=data['seal'],container=info['Id'],image=info['Image'],outputs=data['outputs'],throughput=data['committed_tok_s'],p95=data['p95'],steady=data['steady_decode'],shape=data['shape'],scheduler=scheduler_mix(run,data))


def compare(folder):
    order = (folder/'order').read_text().splitlines()
    assert [l.split()[0] for l in order] == ['gather-eager','graph-gather','graph-gather','gather-eager']
    result=json.loads((folder/'result.json').read_bytes()); arms=[]
    for line in order:
        role, name=line.split(); run=folder.parent/name
        info=json.loads((run/'container.json').read_bytes())[0]
        assert info['Image']=='sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc' and not info['State']['OOMKilled']
        arms.append(inspect_run(run, info, role=='graph-gather'))
    assert len({r['contract'] for r in arms})==1 and len({tuple(r['input_and_client_seal']) for r in arms})==1
    ratios=[]
    for eager,graph in [(arms[0],arms[1]),(arms[3],arms[2])]:
        ratios.append(dict(throughput=graph['throughput']/eager['throughput'],p95={k:graph['p95'][k]/v for k,v in eager['p95'].items()},same_outputs=sum(x==y for x,y in zip(eager['outputs'],graph['outputs'],strict=True))))
    import math
    assert all(math.isclose(pair['throughput'],reported) for pair,reported in zip(ratios,result['paired_ratios'],strict=True))
    for arm in arms: arm.pop('outputs')
    return dict(arms=arms,pairs=ratios,recorded_result=result,scope='Same backend and model, original request events and effective pools. AB/BA short C8 service screen; separate from G3.')


if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1])),indent=2))
