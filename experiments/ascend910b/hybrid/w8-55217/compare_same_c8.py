"""Compare only matching verified closed-loop cells and disclose output drift."""
import json
from pathlib import Path
import sys
import shlex

BASE_IMAGE='sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802'


def load(p):return json.loads(p.read_bytes())


def report(series):
    report=[]; controls={}; seen=set()
    expected_images={'base':BASE_IMAGE,'graph-base':BASE_IMAGE,'candidate':Path('p-eager-build.HEwt1n/image.id').read_text().strip(),'ring':Path('p-graph-build.T9dSBp/image.id').read_text().strip(),'graph-gather':Path('p-graph-build.GW3xe9/image.id').read_text().strip(),'gather-eager':Path('p-graph-build.GW3xe9/image.id').read_text().strip(),'bulk-eager':Path('p-graph-build.ZSyG9l/image.id').read_text().strip(),'mapped-eager':Path('p-graph-build.uS8l4a/image.id').read_text().strip(),'graph-mapped':Path('p-graph-build.uS8l4a/image.id').read_text().strip()}
    for line in (series/'order').read_text().splitlines():
        role,name=line.split();run=series.parent/name;cell=run/'cells/1024-128-c8';m=load(cell/'manifest.json');s=load(cell/'summary.json');rows=[json.loads(line) for line in (cell/'requests.jsonl').read_text().splitlines()];cfg=load(run/'container.json')[0]
        assert cfg['Id']==m['container'] and m['container'] not in seen and m['image']==cfg['Image']==expected_images[role] and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30
        seen.add(m['container']);graph=role.startswith('graph-')
        assert m['cell']==dict(input_tokens=1024,output_tokens=128,concurrency=8,requests=40) and len(rows)==s['ok']==s['attempted']==40
        assert all(r['ok'] and r['received']==128 for r in rows) and s['full_concurrency_seen']
        log=(cell/'server-window.log').read_text();obs=s['observed']
        cmd=m['cmd']; assert cmd[0]=='-lc' and len(cmd)==2 and cmd==cfg['Config']['Cmd']
        _,sep,launch=cmd[1].partition('; exec ');assert sep and launch.startswith('python3 -u -m sglang.launch_server ')
        argv=shlex.split(launch);assert '--forward-hooks' not in argv and ('--disable-cuda-graph' in argv)!=graph
        if graph:
            index=argv.index('--cuda-graph-bs-decode');assert argv[index+1:index+17]==[str(i) for i in range(1,17)]
        if graph:
            assert obs['graph_steps']==obs['steps'] and obs['steps']>0
            assert any('Decode batch, #running-req: 8,' in line and 'npu graph: True' in line for line in log.splitlines())
        else:assert obs['graph_steps']==0
        keys=('cmd','scope','population_sha','source_sha','input_sha','domain','cell','client_sha');identity=[m[k] for k in keys]
        ids={r['seq']:r['ids_sha256'] for r in rows};assert set(ids)==set(range(40))
        if role in ('base','graph-base'):controls[graph]=s,ids,identity
        anchor,rows0,ref=controls[graph];assert ref==identity
        cg=[json.loads(i) for i in (run/'cgroup.jsonl').read_text().splitlines()];assert all(r['memory.swap.current']==0 for r in cg)
        if role=='ring':assert 'backend=acl_ring_async' in (run/'server.log').read_text()
        if role in ('gather-eager','graph-gather'):assert 'STRATA_W8_GATHER_WAVE=1' in cfg['Config']['Env'] and 'STRATA_W8_REGISTERED_WAVE=1' not in cfg['Config']['Env']
        if role=='bulk-eager':assert 'STRATA_W8_REGISTERED_WAVE=1' in cfg['Config']['Env']
        if role in ('graph-mapped','bulk-eager','mapped-eager','gather-eager','graph-gather'):assert 'backend=acl_mapped_device' in (run/'server.log').read_text()
        report.append(dict(role=role,run=name,tok_s=s['committed_tok_s'],relative_to_same_mode_base=s['committed_tok_s']/anchor['committed_tok_s'],middle_decode=s['steady_decode'],p95=s['p95'],matched_response_digests=sum(ids[i]==rows0[i] for i in ids),observed=obs,cgroup_peak=max(r['memory.peak'] for r in cg)))
    return dict(boundary='Single process per arm, 40 requests, 1K input, 128 generated IDs, C8, no logits hooks. Provisional diagnostics; neither G3 nor G2.',arms=report)


if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1])),indent=2))
