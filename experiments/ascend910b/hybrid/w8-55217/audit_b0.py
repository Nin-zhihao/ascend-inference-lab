"""Audit frozen B0 evidence. Sampling includes startup, not equal-KV or steady-state claims."""
from collections import Counter
from pathlib import Path
import hashlib, json, re, statistics, zipfile

ROOT = Path(__file__).resolve().parent
get = lambda f: json.loads(f.read_text())

def payload(path):
    with zipfile.ZipFile(path) as z:
        return [hashlib.sha256(z.read(next(n for n in z.namelist() if n.endswith('/'+s)))).hexdigest() for s in ('data.pkl','data/0')]

def audit(run):
    log = (run/'server.log').read_text(errors='replace')
    memory = (run/'memory-samples.txt').read_text()
    dev = re.findall(r'0000:01:00\.0.*?([0-9]+)\s*/\s*65536',memory)
    rss = re.findall(r'^\s*\d+\s+(\d+)\s+\S+',memory,re.M)
    usage = [float(v) * {'KiB':2**10,'MiB':2**20,'GiB':2**30}[unit] for v,unit in re.findall(r'([\d.]+)([KMG]iB) / 48GiB', memory)]
    refs = get(run/'batch-references.json')['responses']; cells = {}
    for file in run.glob('batch-*.json'):
        if file.stem == 'batch-references': continue
        size = int(file.stem.split('-')[1]); rows = get(file)
        assert len(rows)==size and all(r['output_ids']==refs[i]['output_ids'] and r['text'].strip()==str(i+21) and r['meta_info']['finish_reason']['type']=='stop' for i,r in enumerate(rows))
        cells[size] = dict(exact=size, median_request_e2e_s=statistics.median(r['meta_info']['e2e_latency'] for r in rows))
    return dict(run=run.name, samples=cells, decode_steps=dict(Counter(f'{s}:{g}' for s,g in re.findall(r'Decode batch, #running-req: (\d+).*?npu graph: (True|False)',log))), hbm_board_peak_sample_MiB=max(map(int,dev)), largest_single_process_sample_RSS_KiB=max(map(int,rss)), docker_stats_peak_sample_bytes=int(max(usage)))

def main():
    eg = ROOT/'b0-eager-w8-statefix.vxbUdO'; gr = ROOT/'b0-graph-w8-statefix.m1oX4M'; stock=ROOT/'b0-eager-w8-stock.lN538a'; ref=ROOT.parent/'b0-statefix-w8'
    old=get(ref/'response.json')['output_ids']; new=get(eg/'response.json')['output_ids']; assert old==new and get(stock/'response.json')['output_ids']!=old
    assert get(eg/'forced-first-token.json')['output_ids']==get(ref/'forced-first-token.json')['output_ids'] and get(eg/'short-response.json')['text'].strip()=='4'
    matches=[payload(f)==payload(ref/f.name) for f in sorted(eg.glob('logits-*.pt'))]; assert len(matches)==33
    fields=[json.loads(i) for i in next(eg.glob('experts-*.jsonl')).read_text().splitlines()]; assert {r['layer'] for r in fields}==set(range(40)) and all(r['fields']==fields[0]['fields'] for r in fields)
    row_bytes=sum(d['storage_bytes'] for d in fields[0]['fields'].values())//256
    results=dict(eager=audit(eg), graph=audit(gr), unchanged_logits_payloads=sum(matches), logit_count=len(matches), committed_logits_exact=all(matches[:32]), six_field_bytes_per_expert=row_bytes, all_layers=len(fields), source_input_sha256=(eg/'input.sha256').read_text().split()[0],scope='Short requests. Eager trace uses hooks. Not a performance workload or G1.')
    assert all(f'{s}:True' in results['graph']['decode_steps'] for s in range(1,17)); assert set(results['eager']['samples'])=={1,4,8,16}
    print(json.dumps(results,indent=2))

if __name__=='__main__': main()
