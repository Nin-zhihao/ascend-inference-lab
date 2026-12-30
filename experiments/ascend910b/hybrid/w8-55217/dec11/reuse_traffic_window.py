"""Run one fresh, ordered C8 burst after service startup, with observers enabled only here."""
import hashlib,json,sys,urllib.request
from pathlib import Path

def main(out,dataset):
    raw=dataset.read_bytes();assert hashlib.sha256(raw).hexdigest()=='4098ff12b00fffba7ffb0a7d8dce7afa8bb0ec7695e637ab0f7f5d18c94d95ed';prompts=json.loads(raw)[:8];assert all(len(row)==1024 for row in prompts);ids=[f'traffic-{i}' for i in range(8)]
    marker=out/'traffic-active';marker.touch(exist_ok=False)
    try:
        body=dict(rid=ids,input_ids=prompts,sampling_params=dict(temperature=0,max_new_tokens=64,ignore_eos=True,sampling_seed=42));req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(body).encode(),{'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=1800) as response: rows=json.load(response)
        output={r['meta_info']['id']:r['output_ids'] for r in rows};assert set(ids)==set(output) and len(rows)==8 and all(len(v)==64 and all(type(t) is int and t>=0 for t in v) for v in output.values());(out/'traffic-output.json').write_text(json.dumps(output))
    finally:marker.unlink()

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
