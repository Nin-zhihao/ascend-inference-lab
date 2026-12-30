"""CPU arithmetic calibrated for 910B4-1/CANN9 W8 fused SwiGLU. Reject unknown gate codes."""
import hashlib,io
from pathlib import Path
import numpy as np
import torch

TABLE_SHA='709aa989615c098fada59782acdc950c1a79a226d4fe51c229f5a97ebf3a7fec'
class NativeSwiGLU:
    def __init__(self):
        raw=Path(__file__).with_name('w8_swiglu_910b.npz').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=TABLE_SHA:raise RuntimeError('W8 SiLU table identity mismatch')
        with np.load(io.BytesIO(raw),allow_pickle=False) as t:
            vals=t['lut'];known=t['known'];rule=str(t['scale_rule'])
        if vals.shape!=(65536,) or vals.dtype!=np.float32 or known.shape!=(65536,) or known.dtype!=np.bool_ or rule!='divide' or int(known.sum())!=11844 or not np.isfinite(vals[known]).all():raise ValueError('unsupported W8 activation table')
        self.val=torch.from_numpy(vals);self.known=torch.from_numpy(known)

    def __call__(self,gu):
        if gu.dtype!=torch.bfloat16 or gu.ndim!=2 or gu.shape[-1]!=1024 or gu.device.type!='cpu':raise ValueError('expected CPU BF16 gate/up rows of width 1024')
        gate,up=gu.chunk(2,-1);ids=gate.contiguous().view(torch.int16).int()&65535
        if not bool(self.known[ids].all()):
            bad=ids[~self.known[ids]];raise ValueError('uncalibrated W8 SiLU input: count=%s first_bf16_code=%s'%(bad.numel(),int(bad[0])))
        z=self.val[ids]*up.float();s=z.abs().amax(1)/127.
        if not bool(torch.isfinite(s).all()) or bool((s==0).any()):raise ValueError('uncalibrated nonfinite or zero W8 SwiGLU row scale')
        return (z*(1./s)[:,None]).round().clamp(-128,127).to(torch.int8),s
