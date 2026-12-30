"""Read-only primary screening audit, including real decode coverage and free generation concordance."""
import argparse,json,sys
from pathlib import Path
from audit_service_stream import audit
from audit_g4_capacity import runtime_pools


def compare(folder, reuse=False):
    expected={'graph-base':'9bb457f08c8f','graph-gather':('3b55ad41910c' if reuse else '8f04d5fc236d')}; roles={}; cmds=set();pools=set();mounts=set();ids=set()
    for line in (folder/'order').read_text().splitlines():
        tag,name=line.split();assert tag in expected and tag not in roles
        p=folder.parent/name;cfg=json.loads((p/'container.json').read_bytes())[0];assert cfg['Image'].startswith('sha256:'+expected[tag]) and cfg['Id'] not in ids and not cfg['State']['OOMKilled'];ids.add(cfg['Id'])
        if reuse and tag=='graph-gather':
            assert cfg['Image']=='sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5'
            assert {'STRATA_W8_REUSE_PREFILL=1','STRATA_W8_PUBLISH_PREFILL=1','STRATA_W8_GATHER_WAVE=1','STRATA_W8_DEVICE_PAGER=1'}<=set(cfg['Config']['Env'])
        cmds.add(tuple(cfg['Config']['Cmd']));pool=runtime_pools((p/'server.log').read_text());pools.add(tuple(sorted(pool.items())))
        m=next(m for m in cfg['Mounts'] if m['Destination']=='/model');assert not m['RW'];mounts.add(m['Source'])
        assert cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30;roles[tag]=(p,cfg)
    assert set(roles)==set(expected) and len(cmds)==len(pools)==len(mounts)==1
    out=[]
    for n in (8192,16384):
        for c in (8,16):
            pair={}
            for tag,(p,cfg) in roles.items():
                cell=p/f'cells/{n}-1024-c{c}';m=json.loads((cell/'manifest.json').read_bytes());assert m['scope']=='quick' and m['domain']=='mixed-domain' and m['cell']==dict(input_tokens=n,output_tokens=1024,concurrency=c,requests=max(30,5*c))
                pair[tag]=audit(cell,cfg)
            base,can=pair['graph-base'],pair['graph-gather']; assert base['seal']==can['seal']
            x,y=[r.pop('outputs') for r in (base,can)];out.append(dict(length=n,concurrency=c,throughput_ratio=can['committed_tok_s']/base['committed_tok_s'],p95_ratios={k:can['p95'][k]/v for k,v in base['p95'].items()},different_output_sequences=sum(a!=b for a,b in zip(x,y,strict=True)),n=len(x),arms=pair))
    return dict(pools=dict(next(iter(pools))),cells=out,scope='Primary quick screen only; full token sequence concordance is diagnostic, teacher-forced G1 and formal G3 remain separate.')


if __name__=='__main__':
    folder=Path(sys.argv[1]);print(json.dumps(compare(folder),indent=2))
