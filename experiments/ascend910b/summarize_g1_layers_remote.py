"""Record layer-error bounds from all pre-selected trace comparisons."""
import json
import pathlib

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
rows=[]
for path in sorted(root.glob('e3-logits-g1-candidate-trace-*/observed.json')):
    obj=json.loads(path.read_bytes())
    assert len(obj['layers'])==40*32
    rows.extend(obj['layers'])
assert len(rows)==10240
result={'checked':len(rows),'max_abs':max(row['max_abs'] for row in rows),
        'max_mse':max(row['mse'] for row in rows),
        'allclose':all(row['allclose'] for row in rows),'finite':all(row['finite'] for row in rows)}
(root/'g1-layer-summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
