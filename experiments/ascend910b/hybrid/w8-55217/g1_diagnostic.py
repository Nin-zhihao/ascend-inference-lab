"""Summarize partial paired G1 output at the first failing step; never call a prefix passed."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);a=p.parse_args()
    bas=json.loads((a.base/'reference-verification.json').read_text()); assert bas['reference_steps']==9600;root=a.candidate;done=paired=top=bad=0;worst=0.;first=None;images=0
    for folder in sorted((root/'g1').glob('*'),key=lambda f:(f.name.startswith('image-'),f.name)):
        f=folder/'steps.jsonl';
        if not f.exists():continue
        ref=[json.loads(i) for i in (a.base/'g1'/folder.name/'steps.jsonl').read_text().splitlines()];assert len(ref)==32
        # Driver may be appending the last line. Account only complete newline-terminated records.
        lines=f.read_bytes().splitlines(keepends=True); got=[json.loads(i) for i in lines if i.endswith(b'\n')];assert len(got)<=32
        for i,s in enumerate(got):
            target=ref[i]; assert s['step']==i and s['forced']==target['top'] and s['vocab']==target['vocab'] and s['finite'];paired+=1;top+=s['top']==s['forced'];bad+=s['bad_values'];worst=max(worst,s['max_abs'])
            if s['bad_values'] and first is None:first={'case':folder.name,**s}
        if (folder/'response.json').exists(): assert len(got)==32;done+=1;images+=folder.name.startswith('image-')
    print(json.dumps(dict(completed_cases=done,completed_images=images,compared_steps=paired,top1_matches=top,bad_values=bad,max_abs=worst,first_logit_failure=first,complete_record=(root/'g1-result.json').exists()),indent=2))
if __name__=='__main__':main()
