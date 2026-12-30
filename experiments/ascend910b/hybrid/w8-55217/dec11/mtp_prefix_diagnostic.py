"""Replay the known divergence from a fresh B0 prefix at every depth around it."""
import hashlib,json,sys,urllib.request
from pathlib import Path

out,inputs,base=map(Path,sys.argv[1:]); raw=inputs.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='edaf300c864baab0ccfc198c2d6ce49a6825734df35d34fa16e202172b4bc410'
prompt=json.loads(raw)[0]; oracle=json.loads((base/'response.json').read_bytes())['output_ids']; assert len(oracle)==32
prior_mtp=json.loads((base.parent/'mtp2-base-eager.BWeOmo/frozen32.json').read_bytes())[0]['output_ids'];assert prior_mtp[:8]==oracle[:8] and prior_mtp[8]!=oracle[8]
trace=out/'verify-events.jsonl'
for d in (0,6,7,8,9):
    n=32 if d==0 else 8; start=trace.stat().st_size if trace.exists() else 0
    req=dict(input_ids=prompt+oracle[:d],sampling_params=dict(temperature=0,max_new_tokens=n))
    http=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(req).encode(),{'Content-Type':'application/json'})
    v=json.load(urllib.request.urlopen(http,timeout=600));(out/f'prefix-{d}.json').write_text(json.dumps(v));outputs=v['output_ids'];assert len(outputs)==n and v['meta_info']['prompt_tokens']==len(prompt)+d
    from mtp_verify_chain import reconcile, divergence
    events=[json.loads(s) for s in trace.read_bytes()[start:].splitlines()]
    pairs, origins = reconcile(events, outputs, v['meta_info'])
    steps=[s for s,_ in pairs]; state=[s for _,s in pairs]
    first=divergence(outputs, oracle, d, origins)
    with (out/'diagnostic.jsonl').open('a') as f:
        print(json.dumps(dict(frozen_prefix=d,first_different_absolute_position=first['position'] if first else None,first_divergence=first,raw_verify_count=sum(e['kind']=='verify' for e in events),committed=n,verify=len(steps),state_update_calls=len(state),reproduced_original=(outputs==prior_mtp if d==0 else None),events=events)),file=f)
