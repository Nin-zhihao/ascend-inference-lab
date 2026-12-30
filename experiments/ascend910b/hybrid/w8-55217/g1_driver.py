"""Run unchanged frozen G1 cases. Baseline raw logits are never shared across images/weights."""
import argparse,base64,hashlib,json,shutil,sys,time,urllib.request
from pathlib import Path
from g1_suite import protocol
ROOT=Path('/home/labuser/workspace/strata-w8-55217');FRAMES=Path('/home/labuser/workspace/strata-910b-migration-20261203/project/g1-frames'); SHA='6fbbfa7dfce0dbe8a74b81b9cae4ad3010c0d7f135984150581078a27aaac188'
def post(route,obj):
    req=urllib.request.Request('http://127.0.0.1:18082/'+route,json.dumps(obj).encode(),{'Content-Type':'application/json'});return json.load(urllib.request.urlopen(req,timeout=900))
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['base','candidate']);p.add_argument('out',type=Path);p.add_argument('reference',type=Path,nargs='?');p.add_argument('--limit',type=int,default=300);a=p.parse_args();out=a.out.resolve();man=(ROOT/'g1-frozen.json').read_bytes();assert hashlib.sha256(man).hexdigest()==SHA;spec=json.loads(man);assert len(spec['text'])==200 and len(spec['image'])==100
    cases=[(kind,row) for kind in ('text','image') for row in spec[kind]];assert len({r['name'] for _,r in cases})==300 and all(r['steps']==32 for _,r in cases)
    for r in spec['image']:assert hashlib.sha256((FRAMES/r['filename']).read_bytes()).hexdigest()==r['sha256']
    if a.mode=='base' and shutil.disk_usage(out).free<15*2**30:raise RuntimeError('insufficient room for raw logits')
    if a.mode=='candidate':assert json.loads((a.reference/'g1-result.json').read_text())['manifest']==SHA
    (out/'g1').mkdir(exist_ok=False);marker=out/'g1-active.json';result=dict(manifest=SHA,mode=a.mode,cases=0,steps=0,top1_matches=0,bad_values=0,protocol_pass=0,image_count=0,requested=a.limit)
    for kind,row in cases[:a.limit]:
        name=row['name'];dst=out/'g1'/name;dst.mkdir();assert not marker.exists()
        if kind=='text':route='generate';payload={'input_ids':row['ids'],'sampling_params':dict(temperature=0,max_new_tokens=32,ignore_eos=True)}
        else:
            image='data:image/jpeg;base64,'+base64.b64encode((FRAMES/row['filename']).read_bytes()).decode();route='v1/chat/completions';payload=dict(model='/model',messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=image)),dict(type='text',text=spec['image_prompt'])])],chat_template_kwargs=dict(enable_thinking=False),temperature=0,max_tokens=32,ignore_eos=True)
        temp=out/'g1-next.json';temp.write_text(json.dumps(dict(mode=a.mode,name=name)));temp.replace(marker)
        try:res=post(route,payload)
        finally:marker.unlink(missing_ok=True)
        steps=[json.loads(i) for i in (dst/'steps.jsonl').read_text().splitlines()];assert [s['step'] for s in steps]==list(range(32));assert (res['meta_info']['completion_tokens'] if kind=='text' else res['usage']['completion_tokens'])==32
        if kind=='text':assert res['output_ids']==[s.get('forced',s['top']) for s in steps]
        if a.mode=='candidate':
            rs=[json.loads(l) for l in (a.reference/'g1'/name/'steps.jsonl').read_text().splitlines()];assert [s['forced'] for s in steps]==[r['top'] for r in rs];result['bad_values']+=sum(s['bad_values'] for s in steps);result['top1_matches']+=sum(s['top']==s['forced'] for s in steps)
        if kind=='image':
            free=post(route,dict(payload,max_tokens=128,ignore_eos=False));raw=protocol(free['choices'][0]['message']['content'] or '');(dst/'free.json').write_text(json.dumps(dict(response=free,protocol=raw)));result['protocol_pass']+=int(raw['pass']);result['image_count']+=1
        (dst/'response.json').write_text(json.dumps(res));result['cases']+=1;result['steps']+=32;(out/'g1-progress.json').write_text(json.dumps(result));print(name,flush=True)
        if a.mode=='candidate' and result['bad_values']:raise RuntimeError('G1 logits tolerance failed; preserve evidence before proceeding')
    (out/'g1-result.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
