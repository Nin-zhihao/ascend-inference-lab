"""NPU exact shared-pool fallback with overflow and partial-copy failure."""
import json
import pathlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from e2_host_slots import prepare, native_forward, diff
from vllm_ascend.expert_offload.binding import RoutedExpertRuntime, allocate_buffer
from vllm_ascend.expert_offload.config import RoutedExpertOffloadConfig
from vllm_ascend.expert_offload.slots import SynchronousExpertSlots
from vllm_ascend.expert_offload.storage import FIELDS, HostExpertStore, acl_copy, tensor_layout
from vllm_ascend.expert_offload import storage
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

out=pathlib.Path('/experiment/evidence/e3-pool-test.json')
assert not out.exists()
torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
init_device_properties_triton();assert enable_custom_op()
torch.manual_seed(42)
full=prepare(range(256))
layouts={field:tensor_layout(getattr(full,field),256) for field in FIELDS}
store=HostExpertStore(256,layouts,host_budget_bytes=1024**3,pinned_budget_bytes=4*1024**2)
store.ingest(full,256)
runtime=RoutedExpertRuntime(RoutedExpertOffloadConfig(enabled=True,slots=16))
runtime.fallback=allocate_buffer(layouts,256)
residency=NS(store=store,slots=SynchronousExpertSlots(16,256),owner=allocate_buffer(layouts,16),count=256)
x=torch.randn(4,2048,dtype=torch.bfloat16,device='npu')*.25
probs=torch.softmax(torch.randn(4,8,device='npu'),dim=-1)
overflow=torch.arange(32,dtype=torch.int32,device='npu').reshape(4,8)
weights,physical,count=runtime.select(residency,overflow,False)
assert weights is runtime.fallback and physical is overflow and count==256
expected=native_forward(full,256,x,overflow,probs).cpu()
actual=native_forward(weights,count,x,physical,probs).cpu()
torch.testing.assert_close(actual,expected,rtol=.01,atol=.01)
assert all(owner is None for owner in residency.slots.owners)
before=id(runtime.fallback)
_,_,_=runtime.select(residency,overflow,True)
assert id(runtime.fallback)==before
# Different-layer store must fully republish the same pool. Inject the
# third field-copy failure and ensure the pool isn't marked usable.
other=NS(store=store,slots=SynchronousExpertSlots(16,256),owner=residency.owner,count=256)
counter=0
def fail(dst,src,n,direction):
    global counter
    counter+=1
    if counter==3:raise RuntimeError('injected pool partial-field failure')
    acl_copy(dst,src,n,direction)
with patch.object(storage,'acl_copy',fail):
    try:runtime.select(other,overflow,True)
    except RuntimeError:pass
    else:raise AssertionError('partial pool copy did not fail')
assert runtime.fallback_valid is False
weights,physical,count=runtime.select(other,overflow,True)
assert runtime.fallback_valid
retry=native_forward(weights,count,x,physical,probs).cpu()
torch.testing.assert_close(retry,expected,rtol=.01,atol=.01)
result={'passed':True,'overflow_routes':32,'required_experts':32,'slot_count':16,
        'single_pool_reused':True,'overflow_diff':diff(actual,expected),
        'retry_diff':diff(retry,expected),'partial_pool_copy_not_published':True,
        'stats':runtime.stats}
out.write_text(json.dumps(result,indent=2))
print(json.dumps(result))
