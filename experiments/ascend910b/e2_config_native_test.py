"""Check typed config integration and allocation-free disabled mode in the actual image."""
import json
from types import SimpleNamespace as NS

import torch
import torch_npu
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.expert_offload.config import RoutedExpertOffloadConfig

torch.npu.set_device(0)
torch.npu.synchronize()
before=torch.npu.memory_allocated()
cfg=AscendConfig(sparse_kv_offload_config={})
assert not cfg.routed_expert_offload.enabled
cfg.routed_expert_offload.validate(None,device_family='invalid')
torch.npu.synchronize()
assert torch.npu.memory_allocated()==before
enabled=AscendConfig(routed_expert_offload={'enabled':True,'slots':64,'host_budget_bytes':1024},sparse_kv_offload_config={})
assert isinstance(enabled.routed_expert_offload,RoutedExpertOffloadConfig)
assert enabled.routed_expert_offload.slots==64
context=NS(use_v2_model_runner=True,model_config=NS(enforce_eager=False,quantization='ascend',dtype=torch.bfloat16,is_moe=True),
           parallel_config=NS(enable_expert_parallel=False),speculative_config=None,cache_config=NS(enable_prefix_caching=False))
try:
    enabled.routed_expert_offload.validate(context,device_family='A2')
except ValueError as exc:
    assert 'MRV2 eager' in str(exc)
else:
    raise AssertionError('unsupported graph combination accepted')
print(json.dumps({'passed':True,'disabled_extra_device_bytes':0,'typed_nested_config':True,'invalid_graph_rejected':True}))
