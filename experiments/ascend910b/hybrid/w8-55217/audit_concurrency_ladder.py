"""Summarize C4/C8/C16 from independent, same-order no-hook server arms."""
import json,sys,math,shlex,re
from pathlib import Path
from w8_service_cell import percentile


def audit(series):
    out={};ids=set();roles=[];seals={};clock=None
    images={'base':'sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802','candidate':Path('p-eager-build.HEwt1n/image.id').read_text().strip(),'ring':Path('p-graph-build.T9dSBp/image.id').read_text().strip()}
    for line in (series/'order').read_text().splitlines():
        role,name=line.split();roles.append(role);r=Path(name);cfg=json.loads((r/'container.json').read_bytes())[0];cid=cfg['Id'];assert cid not in ids and cfg['Image']==images[role] and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and not cfg['State']['OOMKilled'];ids.add(cid)
        cmd=cfg['Config']['Cmd'];assert cmd[0]=='-lc' and ' --disable-cuda-graph ' in cmd[1] and '--forward-hooks' not in cmd[1] and '--speculative-' not in cmd[1];assert 'No running processes found in NPU 0' in (r/'npu-after.txt').read_text()
        model=next(m for m in cfg['Mounts'] if m['Destination']=='/model');assert not model['RW'];signature=(cmd,model['Source']);clock=clock or signature;assert clock==signature
        if role!='base':
            backend={'ring':'acl_ring_async','candidate':'acl_sync_mmap'}[role];log=(r/'server.log').read_text();assert len(set(re.findall(r'STRATA_STORE layer=(\d+) slots=128 .*?backend='+backend,log)))==40 and re.search(r'STRATA_FORWARD .*?backend='+backend,log)
        assert all(not json.loads(l)['memory.swap.current'] for l in (r/'cgroup.jsonl').read_text().splitlines());out[role]={};last_end=0
        for c in (4,8,16):
            d=r/'cells'/f'1024-128-c{c}';s=json.loads((d/'summary.json').read_bytes());m=json.loads((d/'manifest.json').read_bytes());rows=list(map(json.loads,(d/'requests.jsonl').read_text().splitlines()));n=max(30,5*c);assert m['scope']=='quick' and m['cell']==dict(input_tokens=1024,output_tokens=128,concurrency=c,requests=n) and m['cmd']==cmd and m['container']==cid and m['image']==images[role];sig=[m[k] for k in ('client_sha','source_sha','domain','input_sha','population_sha')];assert seals.setdefault(c,sig)==sig
            assert s['ok']==s['attempted']==len(rows)==n and {v['seq'] for v in rows}==set(range(n));assert all(v['ok'] and v['received']==v['usage']['completion_tokens']==128 and v['usage']['prompt_tokens']==1024 and v['finish']=='length' for v in rows);assert s['observed']['decode_rows'].get(str(c),0)>0 and s['observed']['graph_steps']==0
            a=min(v['start'] for v in rows);b=max(v['end'] for v in rows);assert a>=last_end;last_end=b;rate=n*128/(b-a);assert math.isclose(rate,s['committed_tok_s']);p95={k:percentile([v[k] for v in rows],.95) for k in ('ttft','tpot_ms','e2e')};assert all(math.isclose(v,s['p95'][k]) for k,v in p95.items())
            out[role][c]=dict(requests=n,committed_tok_s=rate,p95=p95,relative_to_base=rate/out['base'][c]['committed_tok_s'] if role!='base' else 1,observed=s['observed'])
    assert roles==['base','ring','candidate'][:len(roles)] and roles;return dict(arms=out,order=roles,scope='Quick 1024/128 ladder. Each fresh process sees C4 then C8 then C16. Not formal G3, and not matched with standalone cold-start C8.')

if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
