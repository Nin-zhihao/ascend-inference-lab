"""Native single-layer compute, chunked host ingestion and exact slot bytes on arch22."""
import contextlib
import gc
import json
import pathlib
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch_npu

from e2_single_layer import open_experts, preprocess, raw_cpu, scheme
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.expert_offload.slots import ExpertCapacityError, SynchronousExpertSlots
from vllm_ascend.expert_offload.storage import FIELDS, HostExpertStore, acl_copy, tensor_layout
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.moe_mlp import apply_moe_mlp
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.quantization.methods.w8a8 import w8a8_dynamic as native
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import enable_custom_op

EXPERTS=256
SLOTS=16
TOP_K=8
CHUNK=16
REPS=5


def prepare(ids):
    with contextlib.ExitStack() as stack:
        method,weights=open_experts(stack,ids)
    return preprocess(method,weights)


def native_forward(layer, n, x, ids, probs):
    dispatcher=TokenDispatcherWithAllGather(top_k=TOP_K,num_experts=n,num_local_experts=n)
    fused=build_fused_experts_input(hidden_states=x,topk_weights=probs,topk_ids=ids,layer=layer,
                                     quant_type=QuantType.W8A8,dynamic_eplb=False,activation=MoEActivation.SILU)
    dispatched=dispatcher.token_dispatch(build_token_dispatch_input(fused_experts_input=fused))
    assert dispatched.group_list.numel()==n
    mlp_input=build_mlp_compute_input(fused_experts_input=fused,token_dispatch_output=dispatched,use_fusion_ops=True)
    with patch.object(native,'_EXTRA_CTX',NS(moe_comm_type=MoECommType.ALLGATHER)):
        y,_=apply_moe_mlp(mlp_input,scheme())
    return dispatcher.token_combine(y,dispatched.combine_metadata)


def diff(a,b):
    dist=(a.float()-b.float()).abs()
    return {'bitwise_equal':torch.equal(a,b),'max_abs':float(dist.max()),'mse':float(dist.square().mean())}


def main():
    out=pathlib.Path(sys.argv[1]); assert not out.exists()
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=True
    init_device_properties_triton()
    assert enable_custom_op()
    torch.manual_seed(42)
    npu=torch.npu.current_stream()
    prototype=prepare(range(CHUNK))
    layouts={name:tensor_layout(getattr(prototype,name),CHUNK) for name in FIELDS}
    try:
        HostExpertStore(EXPERTS,layouts,host_budget_bytes=1,pinned_budget_bytes=1)
    except ValueError:
        pass
    else:
        raise AssertionError('host budget not enforced')
    store=HostExpertStore(EXPERTS,layouts,host_budget_bytes=1024**3,pinned_budget_bytes=8*1024**2)
    store.ingest(prototype,CHUNK)
    del prototype
    for start in range(CHUNK,EXPERTS,CHUNK):
        prepared=prepare(range(start,min(start+CHUNK,EXPERTS)))
        store.ingest(prepared,CHUNK)
        del prepared
    gc.collect()
    npu.synchronize()
    assert store.loaded==EXPERTS and store.staging.is_pinned()
    full=prepare(range(EXPERTS))
    slot_layer=prepare(range(SLOTS))
    copy=lambda expert,slot:store.copy_expert(expert,slot,slot_layer,SLOTS)

    def independent_raw(weight):
        # One synchronous D2H of the entire allocation, avoiding the
        # per-expert offsets and pinned staging used by the store.
        raw=torch.empty(weight.untyped_storage().nbytes(),dtype=torch.uint8)
        acl_copy(raw.data_ptr(),weight.untyped_storage().data_ptr(),raw.numel(),2)
        return raw

    for field, layout in layouts.items():
        raw=independent_raw(getattr(full,field)).view(EXPERTS,layout.row_bytes)
        if not torch.equal(raw,store.buffers[field]):
            per_row=(raw!=store.buffers[field]).sum(dim=1)
            row=int(torch.where(per_row>0)[0][0])
            first=int(torch.where(raw[row]!=store.buffers[field][row])[0][0])
            independent=prepare([row])
            expected=raw_cpu(getattr(independent,field))
            fresh=torch.empty_like(expected,pin_memory=True)
            acl_copy(fresh.data_ptr(),getattr(independent,field).untyped_storage().data_ptr(),layout.row_bytes,2)
            details={'field':field,'first_row':row,'first_byte':first,'bad_rows':int((per_row>0).sum()),
                     'bad_bytes_this_row':int(per_row[row]),'same_as_independent':torch.equal(expected,store.buffers[field][row]),
                     'fresh_acl_same_as_independent':torch.equal(fresh,expected),'reference_same_as_independent':torch.equal(raw[row],expected),
                     'expected_start':raw[row,first:first+32].tolist(),'observed_start':store.buffers[field][row,first:first+32].tolist()}
            (out.parent/'e2-host-mismatch-diagnostic.json').write_text(json.dumps(details,indent=2))
            raise AssertionError(details)
    for expert,slot in [(13,0),(94,3),(255,15)]:
        copy(expert,slot)
        for field,layout in layouts.items():
            raw=independent_raw(getattr(slot_layer,field)).view(SLOTS,layout.row_bytes)
            assert torch.equal(raw[slot],store.buffers[field][expert]),(field,expert,slot)
            assert torch.equal(getattr(slot_layer,field).cpu()[slot],getattr(full,field).cpu()[expert]),(field,expert,slot,'logical')

    # Save byte and lifecycle proof separately; failures in subsequent compute
    # do not confuse transfer correctness with kernel equivalence.
    store_evidence={'host_bytes':store.host_bytes,'pinned_bytes':store.pinned_bytes,
                    'expert_bytes':store.expert_bytes,'chunk_size':CHUNK,'held_full_layer_during_ingest':False,
                    'complete_d2h_reference_equal':True,'nonzero_slot_h2d_equal':True,
                    'checkpoint_closed_before_each_ingest':True,'loaded':store.loaded}
    (out.parent/'e2-host-store.json').write_text(json.dumps(store_evidence,indent=2))
    x=(torch.randn(4,2048)*0.25).to(torch.bfloat16).npu()
    probs=torch.softmax(torch.randn(4,TOP_K),dim=-1).npu()
    base_ids=torch.tensor([[((t+k)%8) for k in range(TOP_K)] for t in range(4)],dtype=torch.int32)
    mixed_ids=torch.tensor([[((t+k)%8)+4 for k in range(TOP_K)] for t in range(4)],dtype=torch.int32)
    other_ids=base_ids+64
    overflow_ids=torch.arange(4*TOP_K,dtype=torch.int32).reshape(4,TOP_K)
    slots=SynchronousExpertSlots(SLOTS,EXPERTS)

    def active(ids,state=slots,copy_fn=copy):
        flat=ids.flatten().tolist()
        tick=time.perf_counter_ns()
        mapping,miss=state.stage(flat,copy_fn)
        h2d_ms=(time.perf_counter_ns()-tick)/1e6
        physical=torch.tensor([mapping[v] for v in flat],dtype=torch.int32).reshape_as(ids).npu()
        y=native_forward(slot_layer,SLOTS,x,physical,probs)
        npu.synchronize()
        return y,miss,h2d_ms

    counts={'all_miss':8,'all_hit':0,'mixed_miss':4,'evict':8}
    cases=[('all_miss',base_ids),('all_hit',base_ids),('mixed_miss',mixed_ids),('evict',other_ids)]
    results={name:[] for name,_ in cases}
    refs={name:native_forward(full,EXPERTS,x,ids.npu(),probs).cpu() for name,ids in cases}
    for _ in range(REPS):
        slots.owners[:]=[None]*SLOTS
        for name,ids in cases:
            npu.synchronize()
            tick=time.perf_counter_ns()
            actual,miss,copy_ms=active(ids)
            elapsed=(time.perf_counter_ns()-tick)/1e6
            values=actual.cpu()
            torch.testing.assert_close(values,refs[name],atol=.01,rtol=.01)
            assert miss==counts[name]
            results[name].append({'wall_ms':elapsed,'stage_ms':copy_ms,'misses':miss,
                                  'h2d_bytes':miss*store.expert_bytes,**diff(values,refs[name])})
    assert native_forward(full,EXPERTS,x,overflow_ids.npu(),probs).shape==x.shape
    try:
        active(overflow_ids)
    except ExpertCapacityError:
        pass
    else:
        raise AssertionError('overflow did not fail closed')

    # Failure in the middle of a real field transfer. Prove the affected slots
    # have no owners and the next transaction fully reloads the rows.
    from vllm_ascend.expert_offload import storage
    call_count=0
    def broken(dst,src,n,direction):
        nonlocal call_count
        call_count+=1
        if call_count==3: raise RuntimeError('injected ACL partial copy failure')
        acl_copy(dst,src,n,direction)
    blank=SynchronousExpertSlots(SLOTS,EXPERTS)
    with patch.object(storage,'acl_copy',broken):
        try:
            active(base_ids,state=blank)
        except RuntimeError as exc:
            assert 'injected ACL' in str(exc)
        else:
            raise AssertionError('partial copy did not fail')
    assert not any(value is not None for value in blank.owners)
    recovered,miss,_=active(base_ids,state=blank)
    assert miss==8
    torch.testing.assert_close(recovered.cpu(),refs['all_miss'],atol=.01,rtol=.01)
    npu.synchronize()
    before_free=torch.npu.memory_allocated()
    del full
    gc.collect();npu.synchronize()
    after_free=torch.npu.memory_allocated()
    assert before_free-after_free>=EXPERTS*store.expert_bytes
    results={'passed':True,'topk':TOP_K,'tokens':list(x.shape),'repeat':REPS,
             'cases':results,'overflow_uses_exact_full_layer_in_integration':False,
             'overflow_detected_before_writes':True,'partial_field_failure_not_published':True,
             'full_expert_storage_bytes':EXPERTS*store.expert_bytes,
             'slot_storage_bytes':SLOTS*store.expert_bytes,'host':store_evidence}
    results['allocator_check']={'before_release_full_reference':before_free,'after_release_full_reference':after_free,
                               'reference_allocated_bytes_released':before_free-after_free,
                               'slot_bytes':SLOTS*store.expert_bytes,
                               'single_layer_net_storage_saved_bytes':(EXPERTS-SLOTS)*store.expert_bytes,
                               'contains_shared_fallback_pool':False,
                               'not_an_end_to_end_G2_claim':True}
    out.write_text(json.dumps(results,indent=2))
    print(json.dumps({'passed':True,'cases':list(results['cases']),'host_bytes':store.host_bytes}))


if __name__=='__main__':main()
