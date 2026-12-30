"""Check actual imported __file__ via the worker's existing sys.modules; no import on its behalf."""
import hashlib,json,sys
from pathlib import Path
NAMES=('sglang.srt.layers.quantization.modelslim.modelslim','sglang.srt.layers.moe.fused_moe_triton.layer','sglang.srt.hardware_backend.npu.moe.w8_paged_layer','sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent_decode_optimized')
def save(root):
    out=root/'worker-modules.json';mods={}
    for key in NAMES:
        m=sys.modules.get(key)
        if m is None:mods[key]=None;continue
        f=Path(m.__file__).resolve();mods[key]=dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    if mods[NAMES[0]] is None or mods[NAMES[1]] is None:raise ValueError('eager target model modules were not loaded')
    out.write_text(json.dumps(mods,indent=2));return mods
