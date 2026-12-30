"""Compare staged 910B W8 operators against same-checkpoint CPU arithmetic."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu

from w8_dot_test import Matvec, load_expert


def quant(x):
    x = x.float()
    scale = x.abs().amax(-1) / 127
    denominator = torch.where(scale == 0, 1., scale)
    return (x / denominator[:, None]).round().clamp(-128, 127).to(torch.int8), scale


def cpu_project(x, act_scale, weights, scale, dot, mode):
    sums = weights.sum(1, dtype=np.int32)
    out = np.empty((len(x), len(weights)), dtype=np.int32)
    for row, result in zip(x.numpy(), out):
        dot.run(row, weights, sums, result, mode)
    return (torch.from_numpy(out).float() * act_scale[:, None] * scale).bfloat16()


def npu_project(x, act_scale, weights, scale):
    nz = torch_npu.npu_format_cast(torch.from_numpy(weights.T.copy()[None]).npu(), 29)
    assert torch_npu.get_npu_format(nz) == 29
    return torch.ops.npu.npu_grouped_matmul(
        x=[x], weight=[nz], scale=[scale[None].npu()], per_token_scale=[act_scale],
        split_item=2, group_type=0, group_list_type=1,
        group_list=torch.tensor([len(x)], dtype=torch.int64, device='npu'),
        output_dtype=torch.bfloat16)[0]


def compare(a, b):
    a, b = a.cpu(), b.cpu()
    delta = a.float() - b.float()
    return {'different': int((a != b).sum()), 'elements': a.numel(),
            'max_abs': float(delta.abs().max()),
            'rel_l2': float(delta.norm() / b.float().norm().clamp_min(1e-12)),
            'allclose_1e-2': bool(torch.allclose(a.float(), b.float(), atol=1e-2, rtol=1e-2))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    dot = Matvec(args.library)
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(1)
    trace = torch.load(args.trace, weights_only=True)
    x, ids, weights = (trace[k] for k in ('x', 'ids', 'weights'))
    assert x.dtype == torch.bfloat16 and len(x) == len(ids)
    n_xq, n_xs = torch_npu.npu_dynamic_quant(x.npu())
    xq, xs = quant(x)
    combined = torch.zeros_like(x, dtype=torch.float32)
    metrics = {'input_int8': compare(xq, n_xq), 'input_scale': compare(xs, n_xs), 'experts': {}}
    for expert in torch.unique(ids).tolist():
        if expert < 0:
            raise ValueError('Unsupported masked expert in frozen route')
        token, rank = torch.where(ids == expert)
        w = load_expert(args.checkpoint, trace['layer'], expert)
        gu_w = np.concatenate([w['gate_proj'][0], w['up_proj'][0]])
        gu_s = torch.from_numpy(np.concatenate([w['gate_proj'][1], w['up_proj'][1]])).bfloat16()
        d_w, d_s = w['down_proj']
        d_s = torch.from_numpy(d_s.copy()).bfloat16()
        n_gu = npu_project(n_xq[token], n_xs[token], gu_w, gu_s)
        cpu_gu = cpu_project(xq[token], xs[token], gu_w, gu_s, dot, 0)
        n_aq, n_as = torch_npu.npu_dequant_swiglu_quant(n_gu, quant_mode=1, activate_left=True)
        gate, up = cpu_gu.float().chunk(2, dim=-1)
        fp = torch.nn.functional.silu(gate) * up
        aq, act_scale = quant(fp)
        n_y = npu_project(n_aq, n_as, d_w, d_s)
        y = cpu_project(aq, act_scale, d_w, d_s, dot, 0)
        combined.index_add_(0, token, y.float() * weights[token, rank, None].float())
        metrics['experts'][expert] = dict(gate_up=compare(cpu_gu, n_gu),
                                         activation_int8=compare(aq, n_aq),
                                         activation_scale=compare(act_scale, n_as), down=compare(y, n_y))
    metrics['combined_vs_actual_b0'] = compare(combined.bfloat16(), trace['output'])
    metrics['source'] = args.trace.name
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
