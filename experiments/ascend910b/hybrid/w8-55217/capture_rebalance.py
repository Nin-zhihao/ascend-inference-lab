"""Capture two full decode rebalance periods on frozen, split-disjoint requests."""
import argparse,hashlib,json,urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();raw=a.inputs.read_bytes();sha=hashlib.sha256(raw).hexdigest();assert sha=='82eeef60ef2bc00b01ad50710fa9e9f964c11ff7e82713ce9c01441b02892167';x=json.loads(raw);allrows={r['case']:r['input_ids'] for data in x['splits'].values() for r in data};out=a.out/'rebalance';out.mkdir(exist_ok=False);batches=[b for b in x['batches'] if b['concurrency'] in (8,16)];assert len(batches)==4;seal=dict(input_sha=sha,new_tokens=72,mtp=False,batches=batches,scope='separate route-only capture; policy scores fitted on tune and no heldout prompts used in fitting');(out/'seal.json').write_text(json.dumps(seal,indent=2));marker=out/'active-batch'
    for b in batches:
        c=b['concurrency'];name=f"{b['split']}-c{c}";assert not marker.exists();tmp=out/'next-batch';tmp.write_text(name);tmp.replace(marker)
        try:
            request=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(dict(input_ids=[allrows[k] for k in b['cases']],sampling_params=dict(temperature=0,max_new_tokens=72,ignore_eos=True))).encode(),{'Content-Type':'application/json'});resp=json.load(urllib.request.urlopen(request,timeout=900));assert len(resp)==c and all(len(r['output_ids'])==72 for r in resp)
        finally:marker.unlink(missing_ok=True)
        steps=[json.loads(line) for line in (out/'actual-steps.jsonl').read_text().splitlines() if json.loads(line)['batch']==name]; assert [r['step'] for r in steps]==list(range(len(steps)));assert sum(r['mode']=='DECODE' and r['rows']==c for r in steps)>=64,(name,steps);(out/f'{name}.responses.json').write_text(json.dumps(resp));
if __name__=='__main__':main()
