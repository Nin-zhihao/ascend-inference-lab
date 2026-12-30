import argparse,hashlib,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();raw=a.inputs.read_bytes();assert hashlib.sha256(raw).hexdigest()=='82eeef60ef2bc00b01ad50710fa9e9f964c11ff7e82713ce9c01441b02892167';x=json.loads(raw);allrows={r['case']:r['input_ids'] for batch in x['splits'].values() for r in batch};metadata=[]
for b in x['batches']:
    c=b['concurrency'];name=f"{b['split']}-c{c}";out=a.out;marker=out/'active-batch';assert not marker.exists();tmp=out/'next-batch';tmp.write_text(name);tmp.replace(marker)
    try:
        req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(dict(input_ids=[allrows[k] for k in b['cases']],sampling_params=dict(temperature=0,max_new_tokens=8,ignore_eos=True))).encode(),{'Content-Type':'application/json'});resp=json.load(urllib.request.urlopen(req,timeout=300));resp=[resp] if isinstance(resp,dict) else resp;assert len(resp)==c and all(len(r['output_ids'])==8 for r in resp)
    finally:marker.unlink(missing_ok=True)
    (out/(name+'.responses.json')).write_text(json.dumps(resp));steps=[json.loads(i) for i in (out/'actual-steps.jsonl').read_text().splitlines() if json.loads(i)['batch']==name]; assert any(s['mode']=='DECODE' and s['rows']==c for s in steps),(name,steps)
    for s in steps:
        assert len(list(out.glob(f"{name}.l*.s{s['step']:03}.pt")))==40
    metadata.append(dict(**b,batch=name,steps=steps));(out/'fixtures.json').write_text(json.dumps(metadata,indent=2))
