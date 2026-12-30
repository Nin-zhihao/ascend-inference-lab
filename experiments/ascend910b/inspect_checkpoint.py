"""Print checkpoint expert key schema without allocating an NPU tensor."""
import json
import pathlib
from safetensors import safe_open

root=pathlib.Path('/models/35b')
index=json.loads((root/'quant_model_weights.safetensors.index.json').read_bytes())['weight_map']
keys=[key for key in index if 'layers.0.mlp.experts.0.' in key]
rows=[]
for key in keys:
    with safe_open(str(root/index[key]),framework='pt',device='cpu') as stream:
        view=stream.get_slice(key)
        rows.append({'key':key,'file':index[key],'shape':view.get_shape(),'dtype':view.get_dtype()})
print(json.dumps(rows,indent=2))
