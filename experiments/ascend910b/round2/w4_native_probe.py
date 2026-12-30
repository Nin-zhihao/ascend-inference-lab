"""Run the stock W4A8 inference hooks on real ModelSlim layer-0 weights."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from safetensors import safe_open
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm_ascend import utils
from vllm_ascend.quantization.methods.w4a8 import w4a8 as native


def load(root, method):
    fields = method.get_weight(256, 512, 2048, torch.bfloat16)
    fields.update(method.get_dynamic_quant_param(256, 512, 2048, torch.bfloat16))
    index = json.loads((root / 'quant_model_weights.safetensors.index.json').read_bytes())['weight_map']
    prefix = 'model.language_model.layers.0.mlp.experts.'
    with contextlib.ExitStack() as stack:
        files = {}
        for expert in range(256):
            for field, tensor in fields.items():
                w13 = field.startswith('w13_')
                attr = field.split('_', 1)[1]
                chunks = tensor[expert].chunk(2, dim=0) if w13 else (tensor[expert],)
                projections = ('gate_proj', 'up_proj') if w13 else ('down_proj',)
                for proj, dst in zip(projections, chunks):
                    key = f'{prefix}{expert}.{proj}.{attr}'
                    name = index[key]
                    if name not in files:
                        files[name] = stack.enter_context(safe_open(root / name, framework='pt', device='cpu'))
                    value = files[name].get_tensor(key)
                    assert (value.dtype, value.shape) == (dst.dtype, dst.shape), (key, value.dtype, value.shape)
                    dst.copy_(value)
    return fields


def prepare(method, fields):
    layer = torch.nn.Module()
    for name, tensor in fields.items():
        layer.register_parameter(name, torch.nn.Parameter(tensor.npu(), requires_grad=False))
    with patch.object(native, 'get_current_vllm_config', return_value=None), \
         patch.object(native, 'use_cann_megamoe', return_value=False), \
         patch.object(utils, 'get_ascend_config', return_value=SimpleNamespace(weight_nz_mode=1)):
        method.process_weights_after_loading(layer)
    torch.npu.synchronize()
    return layer


def physical_copy(dst_ptr, src_ptr, nbytes, direction):
    import acl
    code = acl.rt.memcpy(dst_ptr, nbytes, src_ptr, nbytes, direction)
    if code:
        raise RuntimeError(f'acl.rt.memcpy direction={direction} bytes={nbytes} code={code}')


def npu_bytes(tensor):
    storage = tensor.untyped_storage()
    host = torch.empty(storage.nbytes(), dtype=torch.uint8)
    physical_copy(host.data_ptr(), storage.data_ptr(), host.numel(), 2)
    return host


def compute(method, layer, x, counts):
    inp = SimpleNamespace(hidden_states=x.npu(), dynamic_scale=None, layer=layer,
                          group_list=torch.tensor(counts, dtype=torch.int64, device='npu'),
                          group_list_type=1, activation=MoEActivation.SILU, swiglu_limit=0.0)
    assert method.supports_fused_activation(inp.activation)
    mid, scale = method.apply_gmm1_act_quant(inp)
    out = method.apply_gmm2(inp, mid, scale)
    torch.npu.synchronize()
    assert mid.dtype == torch.int8 and scale.numel() == len(x)
    assert torch.isfinite(scale).all() and torch.isfinite(out).all()
    return out.cpu(), dict(intermediate=list(mid.shape), scale=list(scale.shape), output=list(out.shape))


def check_candidate_store(method, fields, full, ids, failure_probe=False, copy_probe=False, ready_cold_probe=False):
    from vllm_ascend.expert_offload.binding import allocate_buffer
    from vllm_ascend.expert_offload.schemes import W4_LAYOUTS, validate_w4_layouts
    from vllm_ascend.expert_offload.storage import HostExpertStore, tensor_layout

    torch.npu.reset_peak_memory_stats()
    base = torch.npu.memory_allocated()
    store = None
    for start in range(0, 256, 16):
        chunk = prepare(method, {name: value[start:start + 16] for name, value in fields.items()})
        layouts = {name: tensor_layout(getattr(chunk, name), 16) for name in W4_LAYOUTS}
        validate_w4_layouts(layouts)
        if store is None:
            store = HostExpertStore(256, layouts, host_budget_bytes=1 << 30, pinned_budget_bytes=8 << 20)
        store.ingest(chunk, 16)
        del chunk
    peak_chunks = torch.npu.max_memory_allocated() - base
    slots, fallback = allocate_buffer(store.layouts, 96), allocate_buffer(store.layouts, 256)
    for idx, expert in enumerate(ids):
        store.copy_expert(expert, idx, slots, 96)
    moved, calls = store.copy_runs(fallback, [(e, e + 1) for e in ids])
    copies = {}
    for name, layout in store.layouts.items():
        size = layout.row_bytes
        a, b, c = (npu_bytes(getattr(layer, name)) for layer in (full, slots, fallback))
        for idx, expert in enumerate(ids):
            want = a[expert * size:(expert + 1) * size]
            assert torch.equal(want, b[idx * size:(idx + 1) * size]), (name, expert, 'slot')
            assert torch.equal(want, c[expert * size:(expert + 1) * size]), (name, expert, 'fallback')
        copies[name] = size
    report = dict(chunk_size=16, incremental_chunk_peak_bytes=peak_chunks, bytes_per_expert=store.expert_bytes,
                  fallback_bytes=moved, fallback_copy_calls=calls, field_sizes=copies, physical_slots=96,
                  logical_experts=256, passed=True)
    if failure_probe:
        report['failures'] = check_failure_atomicity(store, slots, fallback, full)
    if copy_probe:
        from w4_copy_queue_probe import measure
        report['copy_probe'] = measure(store, fallback, full, npu_bytes)
    if ready_cold_probe:
        from w4_ready_cold_probe import measure
        report['ready_cold_probe'] = measure(method, store, slots, fallback, full)
    return report


def check_failure_atomicity(store, slots, fallback, full):
    from vllm_ascend.expert_offload import storage
    from vllm_ascend.expert_offload.binding import RoutedExpertRuntime
    from vllm_ascend.expert_offload.config import RoutedExpertOffloadConfig
    from vllm_ascend.expert_offload.slots import SynchronousExpertSlots

    class InjectedTransferError(RuntimeError):
        pass

    runtime = RoutedExpertRuntime(RoutedExpertOffloadConfig(slots=96, expert_scheme='W4A8_DYNAMIC',
                                                           fallback_mode='demand'))
    state = SimpleNamespace(count=256, owner=slots, store=store, slots=SynchronousExpertSlots(96, 256))
    runtime.fallback = fallback
    actual_copy = storage.acl_copy
    report = {}
    for use_fallback in (False, True):
        ok_id, bad_id = 71, 72
        retained = torch.tensor([[ok_id]], dtype=torch.int32, device='npu')
        runtime.select(state, retained, use_fallback, 'prefill' if use_fallback else 'decode')
        if not use_fallback:
            # Fill all slots so the failure overwrites an old owner, not an empty slot.
            state.slots.owners[:] = [ok_id] + list(range(100, 195))
            state.slots.recency[0] = -1
        calls = []

        def fail_after_one(dst, src, size, direction):
            if calls:
                raise InjectedTransferError('injected after a successful real H2D')
            assert direction == storage.ACL_MEMCPY_HOST_TO_DEVICE
            actual_copy(dst, src, size, direction)
            calls.append(size)

        logical = torch.tensor([[bad_id, bad_id]], dtype=torch.int32, device='npu')
        before = runtime.stats.copy()
        with patch.object(storage, 'acl_copy', fail_after_one):
            try:
                runtime.select(state, logical, use_fallback, 'prefill' if use_fallback else 'decode')
            except InjectedTransferError:
                pass
            else:
                raise AssertionError('transfer failure was swallowed')
        assert len(calls) == 1 and before == runtime.stats
        if use_fallback:
            assert not runtime.fallback_valid and not runtime.fallback_experts
        else:
            assert state.slots.owners[0] is None and bad_id not in state.slots.owners
        repaired, mapped, _ = runtime.select(state, logical, use_fallback, 'prefill' if use_fallback else 'decode')
        left, right = [int(i) for i in mapped.cpu().reshape(-1).tolist()]
        assert left == right
        for field, layout in store.layouts.items():
            row = layout.row_bytes
            got = npu_bytes(getattr(repaired, field))[left * row:(left + 1) * row]
            want = npu_bytes(getattr(full, field))[bad_id * row:(bad_id + 1) * row]
            assert torch.equal(got, want), field
        branch = 'fallback' if use_fallback else 'slot_eviction'
        report[branch] = dict(real_h2d_before_injection=calls[0], owner_unpublished=True,
                              retry_all_fields_byte_exact=True, repeated_route=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('--candidate-store', action='store_true')
    parser.add_argument('--failure-probe', action='store_true')
    parser.add_argument('--copy-probe', action='store_true')
    parser.add_argument('--ready-cold-probe', action='store_true')
    args = parser.parse_args()
    if (args.failure_probe or args.copy_probe or args.ready_cold_probe) and not args.candidate_store:
        parser.error('probe extensions require --candidate-store')
    assert not args.result.exists()
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    assert utils.enable_custom_op(), 'ascend C extension unavailable'
    method = object.__new__(native.AscendW4A8DynamicFusedMoEMethod)
    method.quant_method = native.ASCEND_QUANTIZATION_METHOD
    method.tp_size = 1
    method.use_expert_weight_list = False
    method.is_per_channel_weight = True
    ids = [0, 7, 51, 100, 128, 200, 237, 255]
    fields = load(args.checkpoint, method)
    print('stock expert tensors loaded', flush=True)
    full = prepare(method, fields)
    selected = prepare(method, {name: tensor[ids] for name, tensor in fields.items()})
    torch.npu.synchronize()
    reports = {}
    for name in ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale', 'w13_scale_bias', 'w2_scale_bias'):
        a, b = getattr(full, name), getattr(selected, name)
        full_bytes, compact_bytes = npu_bytes(a), npu_bytes(b)
        width, rem = divmod(full_bytes.numel(), 256)
        assert not rem and compact_bytes.numel() == width * len(ids), name
        assert a.storage_offset() == b.storage_offset() == 0
        fmt = int(torch_npu.get_npu_format(a))
        assert int(torch_npu.get_npu_format(b)) == fmt
        assert a.dtype == (torch.int32 if name.endswith('_weight') else (torch.float32 if name.endswith('bias') else torch.int64))
        expected = torch.cat([full_bytes[e * width:(e + 1) * width] for e in ids])
        byte_exact = torch.equal(expected, compact_bytes)
        assert byte_exact, (name, int((expected != compact_bytes).sum()))
        dst = b.untyped_storage().data_ptr()
        # Overwrite only the probe-owned packed buffer to exercise a full H2D restore.
        poison = torch.zeros_like(expected)
        physical_copy(dst, poison.data_ptr(), poison.numel(), 1)
        physical_copy(dst, expected.data_ptr(), expected.numel(), 1)
        assert torch.equal(npu_bytes(b), expected), name
        reports[name] = dict(row_bytes=width, stock_shape=list(a.shape), selected_shape=list(b.shape),
                             dtype=str(a.dtype), format=fmt, roundtrip_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest())
    print('physical packed roundtrip passed', flush=True)
    cases = []
    for small_counts in ([3, 0, 0, 1, 0, 5, 0, 2], [1, 4, 0, 6, 2, 0, 3, 0]):
        x = torch.randn(sum(small_counts), 2048, generator=torch.Generator().manual_seed(218)).to(torch.bfloat16)
        full_counts = [0] * 256
        for i, c in zip(ids, small_counts):
            full_counts[i] = c
        control, _ = compute(method, full, x, full_counts)
        candidate, shapes = compute(method, selected, x, small_counts)
        diff = (control.float() - candidate.float()).abs()
        assert torch.count_nonzero(control) > 0
        assert torch.equal(control, candidate), (float(diff.max()), int(torch.count_nonzero(diff)))
        cases.append(dict(groups=small_counts, max_abs=float(diff.max()), shapes=shapes))
    report = dict(device=torch.npu.get_device_name(0), torch_npu=torch_npu.__version__, expert_ids=ids,
                  fields=reports, bytes_per_expert=sum(f['row_bytes'] for f in reports.values()), cases=cases,
                  kernels=['npu_dynamic_quant', '_C_ascend.grouped_matmul_swiglu_quant_v2', 'npu_grouped_matmul'],
                  stock_kernel_path=True, packed_roundtrip_passed=True, passed=True)
    if args.candidate_store:
        report['candidate_store'] = check_candidate_store(
            method, fields, full, ids, args.failure_probe, args.copy_probe, args.ready_cold_probe)
    args.result.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
