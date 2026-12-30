"""Verify raw async prefetch publication, staging ownership, and exact output on 910B."""
import json
import pathlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import acl
import torch
from e2_host_slots import prepare
from vllm_ascend.expert_offload.binding import allocate_buffer
from vllm_ascend.expert_offload.prefetch import ExpertLookahead
from vllm_ascend.expert_offload.slots import SynchronousExpertSlots
from vllm_ascend.expert_offload.storage import FIELDS, HostExpertStore, tensor_layout

out=pathlib.Path('/experiment/evidence/e4-prefetch-test.json')
assert not out.exists()
torch.npu.set_device(0);torch.npu.config.allow_internal_format=True
source=prepare(range(16))
layouts={name:tensor_layout(getattr(source,name),16) for name in FIELDS}
store=HostExpertStore(16,layouts,host_budget_bytes=128*1024**2,pinned_budget_bytes=4*1024**2)
store.ingest(source,16)
slots=allocate_buffer(layouts,4)
resident=NS(owner=slots,store=store,slots=SynchronousExpertSlots(4,16))
lookahead=ExpertLookahead(store.expert_bytes)
assert lookahead.schedule(resident,7,4)
assert lookahead.pending is not None and all(value is None for value in resident.slots.owners)
assert not lookahead.schedule(resident,8,4), 'staging must be reserved until the event'
lookahead.resolve(resident,{7})
assert resident.slots.owners[0]==7
for name in FIELDS:assert torch.equal(getattr(slots,name).cpu()[0],getattr(source,name).cpu()[7]),name
assert lookahead.schedule(resident,8,4)
lookahead.resolve(resident,{9})
assert 8 not in resident.slots.owners
assert lookahead.schedule(resident,9,4)
lookahead.close()
assert 9 not in resident.slots.owners and lookahead.pending is None
original=acl.rt.memcpy_async
calls=0
def failing(*args):
    global calls
    calls+=1
    return 161002 if calls==3 else original(*args)
with patch.object(acl.rt,'memcpy_async',failing):
    try:lookahead.schedule(resident,10,4)
    except RuntimeError as exc:assert '161002' in str(exc)
    else:raise AssertionError('injected field failure not propagated')
assert lookahead.pending is None and 10 not in resident.slots.owners
mapping,miss=resident.slots.stage([7,10,10],lambda expert,slot:store.copy_expert(expert,slot,resident.owner,4))
assert miss==1
for name in FIELDS:assert torch.equal(getattr(slots,name).cpu()[mapping[10]],getattr(source,name).cpu()[10]),name
result={'passed':True,'pinned_stage_bytes':store.expert_bytes,'scheduled':lookahead.prefetched,
        'used':lookahead.useful,'wasted':lookahead.wasted,'h2d_bytes':lookahead.bytes,
        'no_staging_reuse_before_event':True,'no_publish_on_wrong_route_cancel_or_copy_error':True,
        'exact_all_fields':True}
out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
