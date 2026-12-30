"""Independent G1 verifier; check all 300 input hashes, raw B0 argmax and all comparison records."""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
from g1_suite import protocol
def image_scores(dst):
    free=read(dst/'free.json')['response']; teacher=read(dst/'response.json'); assert teacher['usage']['prompt_tokens']==free['usage']['prompt_tokens']
    for res in (teacher,free):assert res['usage']['prompt_tokens_details']['image_tokens']>0
    text=free['choices'][0]['message']['content'] or ''; m=re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*',text,re.I|re.S)
    return int(protocol(text)['pass']),int(protocol(m.group(1) if m else text)['pass']),teacher['usage']['prompt_tokens']
SHA='6fbbfa7dfce0dbe8a74b81b9cae4ad3010c0d7f135984150581078a27aaac188'
def read(f):return json.loads(f.read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('base',type=Path);p.add_argument('candidate',nargs='?',type=Path);a=p.parse_args();assert hashlib.sha256(a.manifest.read_bytes()).hexdigest()==SHA;spec=read(a.manifest);stats={};top=bad=0;worst=0.;img=[0,0];unwrapped=[0,0];total=0
    for role,root in [('base',a.base),('candidate',a.candidate)]:
        if root is None:continue
        status=read(root/'g1-result.json');assert status['manifest']==SHA and status['mode']==role and status['cases']==300 and status['image_count']==100 and status['steps']==9600 and status['requested']==300
        stats[role]=status
    for kind in ('text','image'):
        for r in spec[kind]:
            name=r['name'];dst=a.base/'g1'/name;steps=[json.loads(i) for i in (dst/'steps.jsonl').read_text().splitlines()];assert [s['step'] for s in steps]==list(range(32));v=steps[0]['vocab'];assert (dst/'logits.f32').stat().st_size==32*4*v;ref=np.memmap(dst/'logits.f32',dtype='<f4',mode='r',shape=(32,v));assert np.isfinite(ref).all() and np.array_equal(ref.argmax(1),[s['top'] for s in steps]);total+=32
            if kind=='text':assert read(dst/'response.json')['output_ids']==[s['top'] for s in steps]
            else:
                raw,unwrap,base_input=image_scores(dst);img[0]+=raw;unwrapped[0]+=unwrap
            if a.candidate is None:continue
            obs=a.candidate/'g1'/name;ys=[json.loads(i) for i in (obs/'steps.jsonl').read_text().splitlines()];assert [i['step'] for i in ys]==list(range(32)) and all(i['finite'] and i['vocab']==v and i['forced']==s['top'] for i,s in zip(ys,steps));top+=sum(i['top']==s['top'] for i,s in zip(ys,steps));bad+=sum(i['bad_values'] for i in ys);worst=max(worst,max(i['max_abs'] for i in ys))
            if kind=='text':assert read(obs/'response.json')['output_ids']==[s['top'] for s in steps]
            else:
                raw,unwrap,cand_input=image_scores(obs);assert cand_input==base_input;img[1]+=raw;unwrapped[1]+=unwrap
    result={'reference_steps':total,'base_protocol':img[0],'base_unwrapped_diagnostic':unwrapped[0],'paired':bool(a.candidate)}
    if a.candidate: result.update(top1=top/total,bad_values=bad,max_abs=worst,candidate_protocol=img[1],candidate_unwrapped_diagnostic=unwrapped[1],passed=bad==0 and top/total>=.999 and img[1]>=img[0]-1)
    print(json.dumps(result,indent=2)); assert a.candidate is None or result['passed']
if __name__=='__main__':main()
