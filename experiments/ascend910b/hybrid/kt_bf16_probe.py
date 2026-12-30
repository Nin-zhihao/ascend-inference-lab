"""Real same-source BF16 cold contribution. Diagnostic only."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch_npu
from kt_kernel import KTMoEWrapper
from safetensors.torch import load_file


def main():
    data = np.load('/probe/tune-single.npz')
    cold = ~np.isin(data['ids'][0], data['slot_owner'])
    assert data['ids'][0, cold].tolist() == [130, 200, 80, 238]
    weights = torch.from_numpy(data['weights'][:, cold].copy())
    x = torch.from_numpy(data['hidden_bf16'].view(np.int16)).view(torch.bfloat16)
    path = Path('/tmp/cold4')
    path.mkdir()
    os.symlink('/probe/cold4.safetensors', path/'model.safetensors')
    state = load_file(str(path/'model.safetensors'))
    prefix = 'model.language_model.layers.0.mlp.experts.'
    gate, up = state[prefix+'gate_up_proj'].float().chunk(2, dim=1)
    down = state[prefix+'down_proj'].float()
    ref = torch.zeros_like(x, dtype=torch.float32)
    for i in range(4):
        g = x.float() @ gate[i].T
        u = x.float() @ up[i].T
        ref += ((torch.nn.functional.silu(g) * u) @ down[i].T) * weights[0, i]
    moe = KTMoEWrapper(layer_idx=0, num_experts=4, num_experts_per_tok=4,
                       hidden_size=2048, moe_intermediate_size=512,
                       gpu_experts_mask=torch.zeros(4, dtype=torch.bool),
                       cpuinfer_threads=4, threadpool_count=1, weight_path=str(path),
                       chunked_prefill_size=16, method='BF16')
    print('before load_weights', flush=True)
    moe.load_weights(torch.arange(4, dtype=torch.int64))
    print('after load_weights', flush=True)
    xn = x.npu()
    ids = torch.arange(4, device='npu', dtype=torch.int64).reshape(1, 4)
    wn = weights.contiguous().npu()
    stream = torch.npu.current_stream()
    torch_npu.npu._subscribe_report(stream)
    active = 0

    def callback(args):
        moe.run_pinned_forward_sync(*args)

    # The staging buffers belong to one generation until its stream drains.
    # Invalidating a generation suppresses writeback even when CPU work finishes.
    def execute(hidden, reject=False):
        nonlocal active
        active += 1
        generation = active
        moe.copy_inputs_to_cpu_buffers(hidden, ids, wn)
        torch_npu.npu._launch_host_func(stream, callback, (hidden, int(stream.npu_stream)))
        if reject:
            active += 1
        stream.synchronize()
        if generation != active:
            return None
        return moe.copy_forward_output_to_device(hidden).cpu().float()

    try:
        warmup = execute(xn)
        assert warmup is not None
        assert execute(-xn, reject=True) is None
        y = execute(xn)
        torch.testing.assert_close(y, warmup, rtol=0, atol=0)
    finally:
        torch_npu.npu._unsubscribe_report(stream)
    torch.testing.assert_close(y, ref, rtol=.01, atol=.001)
    err = (y-ref).abs()
    print(json.dumps({'backend': type(moe.moe).__name__, 'rows': list(y.shape),
                          'cold_ids': data['ids'][0,cold].tolist(), 'max_abs': err.max().item(),
                          'rel_l2': (err.norm()/ref.norm()).item(),
                          'cancelled_writeback_suppressed': True, 'retry_bitwise_equal': True, 'allclose': True}),flush=True)
    if '--compare-sglang-w4' in sys.argv[1:]:
        from paged_w4_probe import NPUW4A8Int8MoEMethod, grouped, load_rows, prepare

        method = NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
        torch.npu.config.allow_internal_format = True
        selected = prepare(load_rows(0, data['ids'][0, cold].tolist()), method)
        out = grouped(selected, method, x.repeat(4, 1), list(range(4)), 4)
        delta = (out.float()*weights.T).sum(dim=0, keepdim=True) - ref
        print(json.dumps({'reference': 'SGLang native W4 vs same-source FP32',
                          'w4_max_abs': delta.abs().max().item(),
                          'w4_rel_l2': (delta.norm()/ref.norm()).item()}), flush=True)

    if "--compare-w4" in sys.argv[1:]:
        # External reference only: this is the existing vLLM Ascend W4 operator path.
        from vllm_ascend import utils
        from w4_native_probe import compute, load, native, prepare
        torch.npu.config.allow_internal_format = True
        assert utils.enable_custom_op()
        method = object.__new__(native.AscendW4A8DynamicFusedMoEMethod)
        method.quant_method = native.ASCEND_QUANTIZATION_METHOD
        method.tp_size = 1
        method.use_expert_weight_list = False
        method.is_per_channel_weight = True
        source = load(Path('/model'), method)
        ids = data['ids'][0, cold].tolist()
        real_w4 = prepare(method, {key: value[ids] for key,value in source.items()})
        out, _ = compute(method, real_w4, x.repeat(4, 1), [1] * 4)
        w4_merge = (out.float() * weights.T).sum(dim=0, keepdim=True)
        drift = (w4_merge-ref).abs()
        print(json.dumps({'reference': 'existing vLLM native W4 vs same-source FP32',
                              'w4_max_abs': drift.max().item(),'w4_rel_l2': (drift.norm()/ref.norm()).item()}),flush=True)


if __name__ == '__main__':
    main()
