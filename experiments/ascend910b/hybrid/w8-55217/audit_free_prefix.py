"""Free-running smoke comparison. Only compare logits while actual input prefixes match."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from audit_p_eager import tensor

def audit(b,c):
    ids=lambda p:json.loads((p/'response.json').read_text())['output_ids']
    a,z=ids(b),ids(c);assert len(a)==len(z)==32
    first=next((i for i in range(len(a)) if a[i]!=z[i]),len(a))
    files=sorted(c.glob('logits-*.pt'));reference=sorted(b.glob('logits-*.pt'));assert [f.name for f in files]==[f.name for f in reference] and len(files)==33
    rows=[]
    for i,(l,r) in enumerate(zip(reference,files)):
        if i>first:break
        u,v=tensor(l),tensor(r);assert u.size==v.size==248320 and np.isfinite(u).all() and np.isfinite(v).all();diff=np.abs(u-v);bad=diff>.01+.01*np.abs(u)
        rows.append(dict(step=i,vocab=len(u),max_abs=float(diff.max()),over_tolerance=int(bad.sum()),frac_over=float(bad.mean()),ref_argmax=int(u.argmax()),candidate_argmax=int(v.argmax()),ref_margin=float(np.diff(np.sort(np.partition(u,-2)[-2:]))[0])))
    return dict(committed=32,prefix_match=first,first_different_id=None if first==32 else dict(step=first,reference=a[first],candidate=z[first]),comparable_steps=rows,post_divergence_steps_excluded=len(files)-len(rows),finite=True,all_comparable_logits_in_tolerance=all(x['over_tolerance']==0 for x in rows),scope='Single free-running 1024-token prompt, comparable prefixes only; not a teacher-forced G1 pass.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);a=p.parse_args();print(json.dumps(audit(a.base,a.candidate),indent=2))
