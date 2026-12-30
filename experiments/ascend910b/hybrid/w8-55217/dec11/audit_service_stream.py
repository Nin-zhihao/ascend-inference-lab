"""Reconcile one measured service cell against its original request stream and scheduler log."""
import hashlib
import json
import math
import re
from pathlib import Path

from w8_service_cell import MANIFEST, observed, percentile, steady


def audit(folder, container, require_full=True, graph=True):
    read=lambda name: json.loads((folder/name).read_bytes())
    m=read('manifest.json'); summary=read('summary.json');cell=m['cell'];c=cell['concurrency'];n=cell['requests'];length=cell['input_tokens'];goal=cell['output_tokens']
    assert m['source_sha']==MANIFEST and m['container']==container['Id'] and m['image']==container['Image'] and m['cmd']==container['Config']['Cmd']
    assert m['scope'] in ('quick','formal') and m['domain'] in ('mixed-domain','same-domain') and goal>1
    rows=[]
    with (folder/'requests.jsonl').open() as f:
        for line in f:
            r=json.loads(line);events=r['events'];times=[r['start']]+[e[0] for e in events]+[r['end']];assert events and all(math.isfinite(t) for t in times) and all(a<=b for a,b in zip(times,times[1:]))
            assert r['ok'] and r['finish']=='length' and r['received']==goal==r['usage']['completion_tokens'] and r['usage']['prompt_tokens']==length
            assert re.fullmatch('[0-9a-f]{64}',r['ids_sha256']) and all(type(k) is int and k>0 for _,k in events) and sum(k for _,k in events)==goal
            for name,value in [('ttft',events[0][0]-r['start']),('tpot_ms',(events[-1][0]-events[0][0])*1000/(goal-1)),('e2e',r['end']-r['start'])]:assert math.isclose(r[name],value,rel_tol=1e-9,abs_tol=1e-6)
            rows.append(r)
    assert len(rows)==summary['ok']==summary['attempted']==n and {r['seq'] for r in rows}==set(range(n))
    wall=max(r['end'] for r in rows)-min(r['start'] for r in rows); tps=n*goal/wall
    assert math.isclose(wall,summary['wall_s']) and math.isclose(tps,summary['committed_tok_s'])
    p95={k:percentile([r[k] for r in rows],.95) for k in ('ttft','tpot_ms','e2e')};assert all(math.isclose(summary['p95'][k],v) for k,v in p95.items())
    segment=steady(rows);assert segment==summary['steady_decode']
    shape=observed((folder/'server-window.log').read_text());assert json.loads(json.dumps(shape))==summary['observed']
    full=c in shape['decode_rows'];assert full==summary['full_concurrency_seen'] and shape['steps']>0
    if require_full and not full:raise ValueError(f'{folder}: requested C{c}, observed {shape["decode_rows"]}')
    expected_graph_steps=shape['steps'] if graph else 0
    if shape['graph_steps'] != expected_graph_steps:raise ValueError(f'{folder}: unexpected graph dispatch')
    outputs=[r['ids_sha256'] for r in sorted(rows,key=lambda r:r['seq'])]
    return dict(committed_tok_s=tps,p95=p95,steady_decode=segment,shape=shape,full=full,output_population_sha=hashlib.sha256(''.join(outputs).encode('ascii')).hexdigest(),outputs=outputs,seal=(m['population_sha'],m['input_sha'],m['client_sha']))
