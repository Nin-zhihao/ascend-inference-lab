"""Independent identity-based text/image summary; never strip Markdown for the G1 score."""
import argparse,hashlib,json,re
from collections import Counter
from pathlib import Path
from g1_suite import protocol

def load(p):return json.loads(p.read_bytes())
def compare(root,base,cand):
    report=load(cand/'paired-verification.json');assert report['paired'] and report['reference_steps']==9600 and report['passed'];spec=load(root/'g1-frozen.json');assert len(spec['image'])==100
    cases=[];mismatches=[];vocab=None;seen=Counter()
    for kind in ('text','image'):
        for case in spec[kind]:
            name=case['name'];c=cand/'g1'/name;b=base/'g1'/name;steps=[json.loads(i) for i in (c/'steps.jsonl').read_text().splitlines()];assert len(steps)==32
            for row in steps:
                vocab=row['vocab'] if vocab is None else vocab;assert row['vocab']==vocab;seen[kind]+=1
                if row['max_abs']!=0:mismatches.append(dict(case=name,step=row['step'],max_abs=row['max_abs']))
            if kind=='image':
                bs,cs=[load(path/'free.json')['response']['choices'][0]['message']['content'] for path in (b,c)];strict=[protocol(s)['pass'] for s in (bs,cs)];unwrapped=[protocol(m.group(1) if (m:=re.fullmatch(r'\s*```(?:json)?\s*(.*?)\s*```\s*',s,re.I|re.S)) else s)['pass'] for s in (bs,cs)];cases.append(dict(name=name,identical=bs==cs,strict=strict,unwrapped=unwrapped,raw_hashes=[hashlib.sha256(s.encode()).hexdigest() for s in (bs,cs)]))
    assert sum(seen.values())==9600;return dict(original_gate=report,vocab=vocab,steps_by_kind=dict(seen),compared_fp32_values=vocab*sum(seen.values()),unequal_logit_steps=len(mismatches),first_unequal=mismatches[:1],images_free_text_identical=sum(c['identical'] for c in cases),free_image_comparisons=cases)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);a=p.parse_args();print(json.dumps(compare(Path.cwd(),a.base,a.candidate),indent=2))
