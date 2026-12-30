"""Free generation on all original C8 prompts with an explicitly ordered batch per wave."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path


def main(out, dataset):
    raw=dataset.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='4098ff12b00fffba7ffb0a7d8dce7afa8bb0ec7695e637ab0f7f5d18c94d95ed'
    prompts=json.loads(raw)[:40]
    assert hashlib.sha256(json.dumps(prompts,separators=(',',':')).encode()).hexdigest()=='f37e8093310e22c64313de38b9adadaabe82d17c59fb8d084090a1b3530723dd'
    marker=out/'memory-window';marker.touch(exist_ok=False)
    try:
        with (out/'ordered40-outputs.jsonl').open('x',buffering=1) as f:
            for start in range(0,40,8):
                keys=[f'ordered40-{i:02}' for i in range(start,start+8)]
                body=dict(rid=keys,input_ids=prompts[start:start+8],sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True, sampling_seed=42))
                req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(body).encode(),{'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=1800) as resp: rows=json.load(resp)
                assert len(rows)==8 and {r['meta_info']['id'] for r in rows}==set(keys)
                for r in rows:
                    info=r['meta_info'];tokens=r['output_ids'];assert info['prompt_tokens']==1024 and info['completion_tokens']==len(tokens)==128 and all(type(t) is int and t>=0 for t in tokens)
                    print(json.dumps(dict(rid=info['id'],tokens=tokens,sha=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())),file=f)
    finally:marker.unlink()


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
