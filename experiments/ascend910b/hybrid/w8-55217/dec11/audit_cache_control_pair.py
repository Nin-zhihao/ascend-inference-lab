"""Qualify the measured C8 comparisons only if per-arm warmup and cache controls hold."""
import json, statistics, sys
from pathlib import Path
from audit_service_stream import audit
from gather_mode_audit import inspect_run


def check(folder):
    def read(p):return json.loads(p.read_bytes())
    arms=[];seed=read(folder/'seed.json');order=[line.split() for line in (folder/'order').read_text().splitlines()]
    assert [t for t,_ in order]==['gather-eager','graph-gather','graph-gather','gather-eager']; prior=''
    for i,(role,name) in enumerate(order):
        p=folder.parent/name;cfg=read(p/'container.json')[0];graph=role=='graph-gather'; expected=(folder/f'cache-{i}').resolve()
        mount,=[m for m in cfg['Mounts'] if m['Destination']=='/root/.cache/sglang/triton'];assert mount['RW'] and Path(mount['Source']).resolve()==expected
        assert cfg['Created']>prior and not cfg['State']['OOMKilled'] and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and 'No running processes found in NPU 0' in (p/'npu-after.txt').read_text(); prior=cfg['Created']
        assert cfg['Image']=='sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc'
        arm=inspect_run(p,cfg,graph);warm=audit(p/'warmup/1024-128-c8',cfg,graph=graph); assert warm['seal']==arm['input_and_client_seal']
        ordered=[json.loads(line) for line in (p/'ordered40-outputs.jsonl').read_text().splitlines()]
        ids={r['rid']:r['tokens'] for r in ordered}; assert len(ordered)==40 and set(ids)=={f'ordered40-{j:02}' for j in range(40)} and all(len(t)==128 for t in ids.values())
        arm['ordered_tokens']=ids
        before,after=read(p/'cache-before.json'),read(p/'cache-after.json');changes=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k));arm.update(cache_changes=changes,preload_binaries=len(seed),warmup_committed_tok_s=warm['committed_tok_s']);arms.append(arm)
    assert len({a['contract'] for a in arms})==len({tuple(a['input_and_client_seal']) for a in arms})==1 and len({a['container'] for a in arms})==4
    ratios=[]
    for e,g in [(0,1),(3,2)]:
        a,b=arms[e],arms[g];ratios.append(dict(speed=b['throughput']/a['throughput'],same_sequences=sum(x==y for x,y in zip(a['outputs'],b['outputs'],strict=True)),p95={k:b['p95'][k]/v for k,v in a['p95'].items()}))
    clean=all(not a['cache_changes'] for a in arms); median=statistics.median(p['speed'] for p in ratios)
    concordance=[]
    for i,j in ((0,1),(3,2),(0,3),(1,2)):
        left,right=arms[i]['ordered_tokens'],arms[j]['ordered_tokens'];first={}
        for rid in left:
            diff=next((pos for pos,(a,b) in enumerate(zip(left[rid],right[rid],strict=True),start=1) if a!=b),None)
            if diff is not None:first[rid]=diff
        concordance.append(dict(arms=[i,j],equal_sequences=40-len(first),first_differing_token=first))
    for arm in arms:
        arm.pop('outputs');arm.pop('ordered_tokens')
    return dict(cache_stable_during_measurement=clean,median_paired_speed=median,passes_rnd_graph_screen=clean and median>=1.5,pairs=ratios,ordered_concordance=concordance,arms=arms,scope='Each role warmed with same full 40-request workload and private copy of one pinned cache. Cache activity checked by SHA/mtime. Free-response concordance and actual batch shapes are separately reported. R&D threshold only.')

if __name__=='__main__': print(json.dumps(check(Path(sys.argv[1])),indent=2))
