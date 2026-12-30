"""Certify text-only G1; does not award the paired multimodal G1 gate."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from verify_g1 import SHA,read
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);p.add_argument('frozen',type=Path);a=p.parse_args();assert hashlib.sha256(a.frozen.read_bytes()).hexdigest()==SHA;spec=read(a.frozen);assert len(spec['text'])==200;top=bad=steps=0;worst=0.; cases=[]
for row in spec['text']:
    n=row['name']; assert row['steps']==32;b=a.base/'g1'/n;c=a.candidate/'g1'/n
    records=[json.loads(i) for i in (c/'steps.jsonl').read_text().splitlines()]; assert [r['step'] for r in records]==list(range(32));v=records[0]['vocab']; assert v==248320 and (b/'logits.f32').stat().st_size==32*4*v
    y=np.memmap(b/'logits.f32',dtype='<f4',mode='r',shape=(32,v));assert np.isfinite(y).all();forced=y.argmax(1).tolist();assert forced==[r['forced'] for r in records]==read(b/'response.json')['output_ids']==read(c/'response.json')['output_ids']; assert all(r['finite'] and r['vocab']==v for r in records)
    t=sum(r['top']==r['forced'] for r in records);m=max(r['max_abs'] for r in records);fail=sum(r['bad_values'] for r in records);top+=t;bad+=fail;worst=max(m,worst);steps+=32;cases.append(dict(name=n,top1=t,bad_values=fail,max_abs=m))
print(json.dumps(dict(manifest=SHA,scope='200 formal text cases only; image quality and whole G1 not evaluated here',cases=len(cases),steps=steps,top1_matches=top,bad_values=bad,max_abs=worst,logit_comparisons=steps*248320,per_case=cases),indent=2)); assert bad==0 and top/steps>=.999
