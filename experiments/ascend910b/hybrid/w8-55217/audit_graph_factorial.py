"""Audit the four measured C8 cells by residence and graph mode, preserving all client arrivals."""
import collections,json,shlex,re,sys
from pathlib import Path
from profile_c8_stream import profile

def normalized(m,graph):
    launch=shlex.split(m['cmd'][1].partition('; exec ')[2]);assert '--forward-hooks' not in launch and not any(x.startswith('--speculative') for x in launch)
    if graph:
        i=launch.index('--cuda-graph-bs-decode');assert launch[i+1:i+17]==list(map(str,range(1,17)));del launch[i:i+17];launch.remove('--disable-cuda-graph-padding')
    else:launch.remove('--disable-cuda-graph')
    return launch

def audit(p,original):
    dirs={'resident_eager':original,'mapped_eager':p/'mapped','resident_graph':p/'graph-base','mapped_graph':p/'graph-mapped'};out={};ref=None;cpu={}
    for tag,folder in dirs.items():
        x,m=profile(folder);graph=tag.endswith('graph');mapped=tag.startswith('mapped');sig=(normalized(m,graph),*[m[k] for k in ('population_sha','source_sha','client_sha','input_sha','domain','cell')]);ref=ref or sig;assert sig==ref;assert x['image']==('sha256:641282f6f59f466497378aea1c640f54e5973b98afb1dbb9115107c9e627928e' if mapped else 'sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802');s=json.loads((folder/'summary.json').read_bytes());obs=s['observed'];assert obs['decode_rows']=={'8':obs['steps']} and obs['steps']>0 and obs['graph_steps']==(obs['steps'] if graph else 0)
        log=((p/'base' if tag=='resident_eager' else folder)/'server-window.log').read_text();f=collections.Counter(tuple(map(int,v)) for v in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',log));assert sum(c*n for (_,n,_),c in f.items())==40*1024 and all(k[2]==0 for k in f)
        out[tag]=dict(tok_s=x['tokens_per_s'],p95=x['p95'],steady=x['steady_decode'],first=x['first_eight_by_start'],rest=x['rest_by_start'],observed=obs,image=x['image'],request_hash=x['requests_sha256'],prefill_shape_counts={'/'.join(map(str,k)):v for k,v in f.items()})
    pairs={}
    for num,den in [('resident_graph','resident_eager'),('mapped_graph','mapped_eager'),('mapped_eager','resident_eager'),('mapped_graph','resident_graph')]:
        a,b=out[num],out[den];pairs[num+'_over_'+den]=dict(throughput=a['tok_s']/b['tok_s'],p95={k:v/b['p95'][k] for k,v in a['p95'].items()})
    return dict(cells=out,ratios=pairs,scope='Four independently launched eager/graph configurations; frozen 1K→128 C8 quick workload. Comparisons are single-run observations on the shared host; no G3 or causal percent breakdown.')

if __name__=='__main__':print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
