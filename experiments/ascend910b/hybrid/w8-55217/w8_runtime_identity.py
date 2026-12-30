"""Read actual module origin in the isolated image, with no board and no source overlay."""
import hashlib,importlib,importlib.util,json,os
from pathlib import Path
names=('sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent_decode_optimized','sglang.srt.layers.quantization.modelslim.modelslim','sglang.srt.layers.moe.fused_moe_triton.layer','sglang.srt.hardware_backend.npu.moe.w8_paged_layer');result={}
for name in names:
    spec=importlib.util.find_spec(name)
    if spec is None:result[name]=None;continue
    m=importlib.import_module(name);p=Path(m.__file__).resolve();assert p==Path(spec.origin).resolve();result[name]=dict(origin=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
print('STRATA_IDENTITY_JSON '+json.dumps(result,sort_keys=True))
