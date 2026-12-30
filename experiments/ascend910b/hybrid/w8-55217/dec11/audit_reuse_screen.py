"""Compare controlled C8 AB/BA cells and retain any numerical or scheduling divergence."""
import gzip
import json
import sys
from pathlib import Path

from audit_g4_capacity import runtime_pools
from scheduler_phase_intervals import analyze,collect_run


def audit(root):
    runs=[]; seals=set(); ids=set(); pools=set();cmds=set(); reference=None
    for line in (root/'order').read_text().splitlines():
        arm,r=line.split();p=Path(r); cell=p/'cells/1024-128-c8'
        read=lambda path:json.loads(path.read_bytes())
        c=read(p/'container.json')[0];m=read(cell/'manifest.json');s=read(cell/'summary.json');env=set(c['Config']['Env'])
        assert c['Image']==m['image']=='sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5' and c['Id']==m['container'] and c['Id'] not in ids
        assert c['HostConfig']['Memory']==c['HostConfig']['MemorySwap']==48*2**30 and not c['State']['OOMKilled']
        assert {'STRATA_W8_REUSE_PREFILL='+arm,'STRATA_W8_GATHER_WAVE=1','STRATA_W8_PUBLISH_PREFILL=1','STRATA_W8_DEVICE_PAGER=1'}<=env
        assert s['ok']==s['attempted']==40 and s['full_concurrency_seen'] and s['observed']['steps']==s['observed']['graph_steps']>0
        ids.add(c['Id']);cmds.add(tuple(m['cmd']));seals.add((m['population_sha'],m['client_sha']))
        pool=runtime_pools((p/'server.log').read_text());pools.add(tuple(sorted(pool.items())))
        requests=[json.loads(v) for v in (cell/'requests.jsonl').read_bytes().splitlines()];assert len(requests)==40 and all(r['ok'] and r['received']==128 for r in requests)
        tokens={r['seq']:r['ids_sha256'] for r in requests};assert len(tokens)==40
        if reference is None:reference=tokens
        raw=collect_run(Path('.'),dict(role='reuse-'+arm,run=r,observed=s['observed']))
        with gzip.open(root/(r+'.json.gz'),'wt') as gz:json.dump(raw,gz)
        try:phases=analyze(raw)
        except AssertionError:phases=dict(comparable=False,reason='Schedule differs from five 8-request decode runs; see raw phase transitions.')
        runs.append(dict(arm=arm,run=r,pools=pool,committed_tok_s=s['committed_tok_s'],p95=s['p95'],observed=s['observed'],different_responses=sum(reference[k]!=v for k,v in tokens.items()),scheduler=phases))
    assert [r['arm'] for r in runs]==['0','1','1','0'] and len(seals)==len(cmds)==1
    return dict(runs=runs,same_pools=len(pools)==1,matched_outputs=all(not r['different_responses'] for r in runs),paired_speed=[runs[j]['committed_tok_s']/runs[i]['committed_tok_s'] for i,j in [(0,1),(3,2)]],scope='Same-image C8 1024/128 AB/BA screening, 40 outputs per arm; not formal G3.')


if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
