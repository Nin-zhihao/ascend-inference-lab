"""Probe KT's unmodified layer loader against the mounted ModelSlim artifact."""
import json
from pathlib import Path

from kt_kernel.utils.loader import CompressedSafeTensorLoader
from safetensors import safe_open

root = Path('/model')
base = 'model.language_model.layers.0'
key = base + '.mlp.experts.0.gate_proj.weight'
loader = CompressedSafeTensorLoader(str(root))
try:
    try:
        loader.load_experts(base)
    except (KeyError, ValueError, TypeError) as exc:
        print('KT_DIRECT_LOAD', type(exc).__name__, str(exc), flush=True)
    else:
        print('KT_DIRECT_LOAD OK', flush=True)
finally:
    loader.close_all_handles()
index = json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
with safe_open(root/index[key], framework='pt', device='cpu') as src:
    weight = src.get_tensor(key)
scale_key = key + '_scale'
with safe_open(root/index[scale_key], framework='pt', device='cpu') as src:
    scale = src.get_tensor(scale_key)
print('MODEL_SLIM', weight.shape, weight.dtype, scale.shape, scale.dtype)
try:
    CompressedSafeTensorLoader._normalize_rawint4_weight(weight, scale, key=key)
except (TypeError, ValueError) as exc:
    print('KT_RAW_WEIGHT', type(exc).__name__, str(exc))
else:
    print('KT_RAW_WEIGHT accepted')
