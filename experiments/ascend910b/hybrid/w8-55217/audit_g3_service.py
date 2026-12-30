"""Per-primary acceptance and crossover metrics: calculate only from real completed service cells."""
import argparse,json,math,statistics
from pathlib import Path
from w8_service_cell import MANIFEST,percentile

def gate(primary):
    good=[r for r in primary if r['ratios']['throughput']>=1.10 and max(r['ratios'][k] for k in ('ttft','tpot_ms','e2e'))<=1.05];floor=all(r['ratios']['throughput']>=.90 and max(r['ratios'][k] for k in ('ttft','tpot_ms','e2e'))<=1.10 for r in primary);return dict(above_target=[(r['input'],r['c']) for r in good],all_meet_floor=floor,pass_g3=len(good)>=2 and any(r['c']==8 for r in good) and floor)

def check_cell(folder,info,n,c,domain):
    read=lambda f:json.loads((folder/f).read_bytes());m=read('manifest.json');r=read('summary.json');primary=n in (8192,16384) and c in (8,16);expected=max(200,20*c) if primary else max(30,5*c);rows=[json.loads(line) for line in (folder/'requests.jsonl').read_text().splitlines()];assert m['scope']=='formal' and m['source_sha']==MANIFEST and m['domain']==domain and m['container']==info['Id'] and m['image']==info['Image'] and (m['cell']['input_tokens'],m['cell']['output_tokens'],m['cell']['concurrency'],m['cell']['requests'],m['cell']['primary'])==(n,1024,c,expected,primary);assert len(rows)==expected and all(x['ok'] and x['received']==1024 and x['usage']['prompt_tokens']==n and x['usage']['completion_tokens']==1024 and x['finish']=='length' for x in rows) and {x['seq'] for x in rows}==set(range(expected));dur=max(x['end'] for x in rows)-min(x['start'] for x in rows);val={'throughput':expected*1024/dur,**{k:percentile([x[k] for x in rows],.95) for k in ('ttft','tpot_ms','e2e')}};assert math.isclose(val['throughput'],r['committed_tok_s']) and all(math.isclose(val[k],r['p95'][k]) for k in ('ttft','tpot_ms','e2e')) and r['full_concurrency_seen'] and r['observed']['graph_steps']==0;return val,(m['population_sha'],m['input_sha'],m['client_sha'])

def audit(root,order):
    roles=['base','candidate','candidate','base','base','candidate'];dirs=order.read_text().splitlines();assert len(dirs)==6;arms={k:[] for k in set(roles)};imgs={};ids=set();prior='';lineups=[]
    for role,line in zip(roles,dirs):
        tag,name=line.split();assert role==tag;run=root/name;info=json.loads((run/'container.json').read_text())[0];stop=(run/'npu-after.txt').read_text();assert 'No running processes found in NPU 0' in stop and not info['State']['OOMKilled'] and info['Id'] not in ids and info['Created']>prior;prior=info['Created'];ids.add(info['Id']);imgs.setdefault(role,info['Image']);assert info['Image']==imgs[role];cmd=str(info['Config']['Cmd']);assert '--disable-cuda-graph' in cmd and '--forward-hooks' not in cmd and '--speculative-' not in cmd and info['HostConfig']['Memory']==info['HostConfig']['MemorySwap']==48*2**30;mount=next(x for x in info['Mounts'] if x['Destination']=='/model');lineups.append((mount['Source'],mount['RW']));arms[role].append((run,info))
    assert imgs['base']!=imgs['candidate'] and len(set(lineups))==1 and not lineups[0][1];out={}
    for domain in ('mixed-domain','same-domain'):
        cells=[]
        for n in (1024,2048,4096,8192,16384,32768):
            for c in (1,2,4,8,16):
                values={};seals=set()
                for role in arms:
                    values[role]=[]
                    for run,info in arms[role]:
                        val,seal=check_cell(run/'cells'/domain/f'{n}-c{c}',info,n,c,domain);values[role].append(val);seals.add(seal)
                assert len(seals)==1;ratios={k:[b[k]/a[k] for a,b in zip(values['base'],values['candidate'])] for k in values['base'][0]};cells.append(dict(input=n,c=c,primary=n in (8192,16384) and c in (8,16),ratios={k:statistics.median(v) for k,v in ratios.items()},paired_ratio_range={k:[min(v),max(v)] for k,v in ratios.items()},rounds=values))
        out[domain]=dict(cells=cells,result=gate([r for r in cells if r['primary']]))
    return dict(boundary='Per-process committed token/s and request P95, median of three paired ratios; ranges describe observed rounds, not confidence intervals. Mixed domain adjudicates G3, same domain diagnostic.',images=imgs,domains=out,pass_g3=out['mixed-domain']['result']['pass_g3'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('order',type=Path);print(json.dumps(audit(Path.cwd(),p.parse_args().order),indent=2))
