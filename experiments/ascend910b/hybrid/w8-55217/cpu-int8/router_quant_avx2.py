"""Opt-in execution of the calibrated W8 router quantizer using the AVX2 row kernel."""
import ctypes
from pathlib import Path
import torch
from .w8_router_input import router_input_quant


class Avx2RouterQuant:
    def __init__(self):
        self.library=ctypes.CDLL(str(Path(__file__).with_name('router_quant_avx2.so')))
        self.fn=self.library.strata_quantize_rows
        self.fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t]*2
        self.fn.restype=ctypes.c_int
        self.calls=0
        self.fallbacks=0

    def __call__(self,x):
        if x.device.type!='cpu' or x.dtype!=torch.bfloat16 or x.ndim!=2 or not x.is_contiguous() or not x.shape[0] or x.shape[1]%16:
            self.fallbacks+=1
            return router_input_quant(x)
        q=torch.empty(x.shape,dtype=torch.int8);scales=torch.empty(x.shape[0],dtype=torch.float32)
        rc=self.fn(x.data_ptr(),q.data_ptr(),scales.data_ptr(),x.shape[0],x.shape[1])
        if rc==1:
            self.fallbacks+=1
            return router_input_quant(x)
        if rc:raise RuntimeError(f'W8 router quantizer rejected shape {tuple(x.shape)}: {rc}')
        self.calls+=1
        return q,scales
