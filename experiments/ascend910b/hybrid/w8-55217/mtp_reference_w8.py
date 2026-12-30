"""Check real MTP2 counters and greedy output IDs; speculative rows are not committed tokens."""
import argparse,hashlib,json,math,urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('inputs',type=Path);p.add_argument('base',type=Path);a=p.parse_args();raw=a.inputs.read_bytes();assert hashlib.sha256(raw).hexdigest()=='edaf300c864baab0ccfc198c2d6ce49a6825734df35d34fa16e202172b4bc410';ref=json.loads((a.base/'batch-references.json').read_text());longref=json.loads((a.base/'response.json').read_text())['output_ids'];out=a.out;summary=[]
    def go(name,inputs,n,expected):
        data=dict(**inputs,sampling_params=dict(temperature=0,max_new_tokens=n));req=urllib.request.Request('http://127.0.0.1:18082/generate',json.dumps(data).encode(),{'Content-Type':'application/json'});v=json.load(urllib.request.urlopen(req,timeout=600));rows=v if isinstance(v,list) else [v];(out/f'{name}.json').write_text(json.dumps(rows));assert len(rows)==len(expected);counts=[]
        for r,target in zip(rows,expected):
            info=r['meta_info'];ct=info['spec_verify_ct'];prop=info['spec_num_proposed_drafts'];hit=info['spec_num_correct_drafts'];assert ct>0 and prop==ct*2 and 0<=hit<=prop;assert info['completion_tokens']==len(r['output_ids']);counts.append(dict(verified=ct,proposed=prop,accepted=hit,committed=len(r['output_ids']),same_tokens=r['output_ids']==target))
        summary.append(dict(case=name,rows=counts));(out/'mtp-results.json').write_text(json.dumps(summary,indent=2)); assert all(r['same_tokens'] for r in counts),name
    go('frozen32',{'input_ids':json.loads(raw)[0]},32,[longref]);
    for c in (1,4,8,16):go(f'c{c}',{'text':ref['prompts'][:c]},12,[r['output_ids'] for r in ref['responses'][:c]])
if __name__=='__main__':main()
