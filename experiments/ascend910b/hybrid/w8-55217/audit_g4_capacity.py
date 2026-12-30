"""Freeze B0-C4 three-process envelope, then compare tested capacities without extrapolation."""
import json,sys,statistics,re
from pathlib import Path

def load(p):return json.loads(p.read_bytes())
def runtime_pools(log):
    caps = re.findall(r'^\[[^\n]+?\] max_total_num_tokens=(\d+), chunked_prefill_size=(\d+), max_prefill_tokens=\d+, max_running_requests=(\d+), context_len=(\d+),',log,re.M)
    gdn = re.findall(r'Mamba Cache is allocated\. max_mamba_cache_size: (\d+)',log)
    if len(set(caps))!=1 or len(set(gdn))!=1:
        raise ValueError('Missing or ambiguous rank-local capacity report')
    tokens,chunk,running,ctx=map(int,caps[0]);return dict(actual_total_tokens=tokens,chunked_prefill_size=chunk,max_running_requests=running,context_len=ctx,mamba_slots=int(gdn[0]))

def evidence(run,role,c):
    cfg=load(run/'container.json')[0];row=load(run/'cells'/f'8192-1024-c{c}'/'cell.json');assert cfg['Id']==row['container'] and cfg['Image']==row['image'] and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and not cfg['State']['OOMKilled'] and 'No running processes found in NPU 0' in (run/'npu-after.txt').read_text();assert row['requests']==max(30,5*c) and row['c']==c and row['image']=={'base':'sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802','candidate':'sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810'}[role];return row,cfg

def envelope(q):
    roots=[Path(v) for v in (q/'anchors').read_text().splitlines()];assert len(roots)==len(set(roots))==3;rows=[evidence(r,'base',4)[0] for r in roots];assert len({r['container'] for r in rows})==3 and len({r['population_sha'] for r in rows})==len({r['client_sha'] for r in rows})==1 and all(r['full'] and not r['retractions_observed'] for r in rows);return {k:1.10*statistics.median(r['p95'][k] for r in rows) for k in rows[0]['p95']}
def audit(q):
    env=load(q/'envelope.json');assert env==envelope(q);arms={};seal={};launch=None;cids=set()
    for line in (q/'scan-order').read_text().splitlines():
        role,name=line.split();p=Path(name);cells={};assert role not in arms
        for c in (1,2,4,6,8,12,16,24,32):
            v,cfg=evidence(p,role,c);sig=(v['population_sha'],v['client_sha']);assert seal.setdefault(c,sig)==sig
            launch=launch or cfg['Config']['Cmd'];assert launch==cfg['Config']['Cmd'];cells[c]=dict(meets=v['full'] and not v['retractions_observed'] and all(t<=env[k] for k,t in v['p95'].items()),p95=v['p95'],full=v['full'],retractions=v['retractions_observed'])
        assert cfg['Id'] not in cids;cids.add(cfg['Id']);arms[role]=dict(runtime_pools=runtime_pools((p/'server.log').read_text()),cells=cells,max_tested_pass=max([0]+[k for k,v in cells.items() if v['meets']]))
    assert set(arms)=={'base','candidate'};b=arms['base']['max_tested_pass'];k=arms['candidate']['max_tested_pass'];bounded=0<b<32;return dict(envelope=env,arms=arms,actual_pool_layouts_match=arms['base']['runtime_pools']==arms['candidate']['runtime_pools'],baseline_bounded_on_test_grid=bounded,ratio_on_test_grid=k/b if b else None,capacity_criterion_on_grid=bool(bounded and k>=8 and k>=1.5*b),scope='Grid 1/2/4/6/8/12/16/24/32 only. Do not extrapolate to untested concurrencies or contexts; a baseline passing the common ceiling has no measured upper boundary. Not G3.')
if __name__=='__main__':q=Path(sys.argv[1]);print(json.dumps((envelope if sys.argv[2]=='anchor' else audit)(q),indent=2))
