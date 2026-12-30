"""Read-only storage and native scheme observation for the stock W4 baseline."""
from collections import Counter

import torch
import torch_npu

from kv_observer import KVObserver


class W4NativeObserver(KVObserver):
    def describe_w4_baseline(self):
        runner = self.model_runner
        storages = {}
        schemes = Counter()
        layers = []
        for param in runner.model.parameters():
            if param.device.type == 'npu':
                data = param.untyped_storage()
                storages[data.data_ptr()] = data.nbytes()
        for name, layer in runner.model.named_modules():
            method = getattr(layer, 'quant_method', None)
            scheme = getattr(method, 'quant_method', None)
            if not hasattr(layer, 'w13_weight'):
                continue
            scheme_name = type(scheme).__name__
            schemes[scheme_name] += 1
            if scheme_name != 'AscendW4A8DynamicFusedMoEMethod':
                continue
            fields = {}
            for field in ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale',
                          'w13_scale_bias', 'w2_scale_bias', 'w13_weight_offset', 'w2_weight_offset'):
                tensor = getattr(layer, field)
                fields[field] = dict(dtype=str(tensor.dtype), shape=list(tensor.shape),
                                     format=int(torch_npu.get_npu_format(tensor)), storage_bytes=tensor.untyped_storage().nbytes())
            layers.append(dict(name=name, scheme=scheme_name, fields=fields))
        return dict(kv=self.describe_frozen_kv(), w4_layers=len(layers), layers=layers, schemes=dict(schemes),
                    npu_weight_storage_bytes=sum(storages.values()), allocated=torch.npu.memory_allocated(),
                    reserved=torch.npu.memory_reserved(), peak_allocated=torch.npu.max_memory_allocated())
