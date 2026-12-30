"""Report small same-prefix precision diagnostic without changing the G1 threshold."""
import json
import pathlib
import sys
import torch

root=pathlib.Path('/experiment/evidence')
first,second=sys.argv[1:3]
a=root/('e3-logits-'+first)
b=root/('e3-logits-'+second)
aa=json.loads((a/'observed.json').read_bytes());bb=json.loads((b/'observed.json').read_bytes())
assert aa['argmax']==bb['forced_ids']
rows=[]
for index in range(aa['steps']):
    x=torch.load(a/(str(index)+'.pt'),weights_only=True)
    y=torch.load(b/(str(index)+'.pt'),weights_only=True)
    finite=torch.isfinite(x)&torch.isfinite(y)
    delta=(x-y).abs()
    # b1 is the reference when comparing the disabled path to a candidate
    # oracle sequence. The teacher sequence may originate from either side.
    close=torch.isclose(x,y,rtol=.01,atol=.01) if second.startswith('b1') else torch.isclose(y,x,rtol=.01,atol=.01)
    rows.append({'step':index,'top1_equal':int(x.argmax())==int(y.argmax()),'all_finite':bool(finite.all()),
                 'allclose':bool(close.all()),'max_abs':float(delta.max()),
                 'mse':float(delta.square().mean()),'elements_outside_tolerance':int((~close).sum())})
result={'steps':len(rows),'top1_matches':sum(r['top1_equal'] for r in rows),
        'allclose_passes':sum(r['allclose'] for r in rows),'rows':rows,'threshold':{'atol':.01,'rtol':.01},
        'official_G1':False}
(root/('e3-logits-compare-'+second+'.json')).write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'}))
