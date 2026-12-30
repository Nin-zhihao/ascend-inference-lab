"""Arch22 ordinary INT4 slot probe using the pinned SGLang native GMM chain."""
import ctypes
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu
from safetensors import safe_open
from sglang.srt.hardware_backend.npu.moe.activation import NPUSwigluQuant
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_w4a8_int8_moe import (
    NPUW4A8Int8MoEMethod,
)
from slots import SynchronousExpertSlots

FIELDS = ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale',
          'w13_scale_bias', 'w2_scale_bias')
SLOTS, EXPERTS = 112, 256


def load_rows(layer_id=0, experts=range(EXPERTS)):
    root = Path('/model')
    index = json.loads((root/'quant_model_weights.safetensors.index.json').read_text())['weight_map']
    fields = {}
    with ExitStack() as stack:
        files = {}
        for field in FIELDS:
            prefix, attr = field.split('_', 1)
            projs = ('gate', 'up') if prefix == 'w13' else ('down',)
            rows = []
            for expert in experts:
                parts = []
                for proj in projs:
                    key = f'model.language_model.layers.{layer_id}.mlp.experts.{expert}.{proj}_proj.{attr}'
                    filename = index[key]
                    if filename not in files:
                        files[filename] = stack.enter_context(safe_open(root/filename, framework='pt'))
                    parts.append(files[filename].get_tensor(key))
                rows.append(torch.cat(parts))
            fields[field] = torch.stack(rows)
    return fields


def prepare(fields, method):
    layer = torch.nn.Module()
    for key, value in fields.items():
        layer.register_parameter(key, torch.nn.Parameter(value.npu(), requires_grad=False))
    for prefix in ('w13', 'w2'):
        method.process_weights_after_loading(layer, prefix)
    torch.npu.synchronize()
    return layer


def physical_copy(dst, src, size, direction):
    code = ACL(dst, size, src, size, direction)
    if code:
        raise RuntimeError(f'aclrtMemcpy direction={direction} returned {code}')


def physical_rows(layer, count):
    rows = {}
    for name in FIELDS:
        tensor = getattr(layer, name)
        size = tensor.untyped_storage().nbytes()
        assert size % count == 0 and tensor.storage_offset() == 0
        dst = torch.empty(size, dtype=torch.uint8)
        physical_copy(dst.data_ptr(), tensor.untyped_storage().data_ptr(), size, 2)
        rows[name] = dst.view(count, -1)
    return rows


def grouped(layer, method, x, ids, count):
    ids = np.array(ids)
    order = np.argsort(ids, kind='stable')
    groups = torch.from_numpy(np.bincount(ids, minlength=count)).npu()
    x = x[torch.from_numpy(order)].npu()
    info = SimpleNamespace(**{name: getattr(layer, name) for name in FIELDS})
    gate = method.apply(info, x, groups, None, torch.bfloat16, 'w13', 1)
    mid, scale = NPUSwigluQuant()._apply_activation(gate)
    result = method.apply(info, mid, groups, scale, torch.bfloat16, 'w2', 1).cpu()
    return result[torch.from_numpy(order.argsort())]


def main():
    global ACL
    ACL = ctypes.CDLL('libascendcl.so').aclrtMemcpy
    ACL.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    torch.npu.set_device(0)
    assert '910B' in torch.npu.get_device_name(0)
    torch.npu.config.allow_internal_format = True
    method = NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
    raw = load_rows()
    full = prepare(raw, method)
    slots = prepare({key: value[:SLOTS] for key, value in raw.items()}, method)
    host = physical_rows(full, EXPERTS)
    size = sum(x.shape[1] for x in host.values())
    assert size == 1609728
    for name, rows in host.items():
        a, b = getattr(full, name), getattr(slots, name)
        assert torch_npu.get_npu_format(a) == torch_npu.get_npu_format(b) == (29 if name.endswith('_weight') else 2)
        assert b.untyped_storage().nbytes() == SLOTS * rows.shape[1]

    def copy(expert, slot, *, fail=False, source=host):
        for i, (name, rows) in enumerate(source.items()):
            width = rows.shape[1]
            dst = getattr(slots, name).untyped_storage().data_ptr() + slot * width
            physical_copy(dst, rows[expert].data_ptr(), width, 1)
            if fail and i == 0:
                raise InterruptedError('failure after first field')

    screen = '--screen' in sys.argv[1:]
    cases = ('single', 'decode4', 'decode8', 'decode16', 'verify4', 'verify8',
             'verify16', 'prefill', 'mixed') if screen else ('hit', 'cold_repeat', 'boundary14', 'overflow15')
    for name in cases:
        fixture = np.load(f'/probe/tune-{name}.npz')
        hidden = torch.from_numpy(fixture['hidden_bf16'].view(np.int16)).view(torch.bfloat16)
        ids = fixture['ids'].flatten().tolist()
        x = hidden.repeat_interleave(8, dim=0)
        weight = torch.from_numpy(fixture['weights'])
        state = SynchronousExpertSlots(SLOTS, EXPERTS)
        state.stage(fixture['slot_owner'].tolist(), copy)
        baseline_begin = time.perf_counter_ns()
        reference = grouped(full, method, x, ids, EXPERTS)
        baseline_ns = time.perf_counter_ns() - baseline_begin
        candidate = torch.empty_like(reference)
        order = list(dict.fromkeys(ids))
        pages = 0
        timeline = []
        begin = time.perf_counter_ns()
        for start in range(0, len(order), SLOTS):
            wave = order[start:start+SLOTS]
            wave_begin = time.perf_counter_ns()
            mapping, moves = state.stage(wave, copy)
            staged = time.perf_counter_ns()
            if not screen:
                actual = physical_rows(slots, SLOTS)
                for expert, slot in mapping.items():
                    for field in FIELDS:
                        assert torch.equal(actual[field][slot], host[field][expert]), (field, expert)
            pages += moves
            rows = [i for i, expert in enumerate(ids) if expert in mapping]
            candidate[rows] = grouped(slots, method, x[rows], [mapping[ids[i]] for i in rows], SLOTS)
            done = time.perf_counter_ns()
            timeline.append({'rows': len(rows), 'moves': moves, 'stage_ns': staged-wave_begin,
                             'compute_and_output_ns': done-staged})
        candidate_ns = time.perf_counter_ns() - begin
        if screen:
            delta = (candidate.float()-reference.float()).abs()
            print(json.dumps({'case': name, 'baseline_ns': baseline_ns, 'candidate_ns': candidate_ns,
                              'max_abs': delta.max().item(), 'close': torch.allclose(candidate,reference,rtol=.01,atol=.001),
                              'copy_submits': pages*len(FIELDS), 'h2d_bytes': pages*size,
                              'timeline': timeline}), flush=True)
            continue
        torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
        a, b = [(v.view(*weight.shape, -1).float()*weight.unsqueeze(-1)).sum(1) for v in (candidate, reference)]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        print(json.dumps({'case': name, 'unique': len(order), 'waves': (len(order)+111)//112,
                          'h2d_experts': pages, 'expert_bytes': size, 'exact': True}), flush=True)
    if screen:
        return
    cold = next(i for i in range(EXPERTS) if i not in state.owners)
    try:
        state.stage([cold], lambda expert, slot: copy(expert, slot, fail=True))
    except InterruptedError:
        assert cold not in state.owners and None in state.owners
    else:
        raise AssertionError('injected transfer failure did not propagate')
    mapping, misses = state.stage([cold], copy)
    assert misses == 1
    for field, rows in physical_rows(slots, SLOTS).items():
        assert torch.equal(rows[mapping[cold]], host[field][cold])
    # Reuse the physical address for the same logical ID from a second layer.
    second = physical_rows(prepare(load_rows(1, [cold]), method), 1)
    assert any(not torch.equal(second[name][0], host[name][cold]) for name in FIELDS)
    other_layer = SynchronousExpertSlots(SLOTS, EXPERTS)
    mapping, misses = other_layer.stage([cold], lambda _, slot: copy(0, slot, source=second))
    assert misses == 1
    for field, rows in physical_rows(slots, SLOTS).items():
        assert torch.equal(rows[mapping[cold]], second[field][0])
    print(json.dumps({'partial_copy_retry': True, 'cross_layer_invalidation': True}), flush=True)


if __name__ == '__main__':
    main()
