"""Compare Ascend chunk GDN and the selected single-token GDN decode kernel."""

import json

import torch
import torch_npu  # noqa: F401  # Register NPU device and operators.
from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu
from sgl_kernel_npu.fla.fused_sigmoid_gating_recurrent_decode_optimized import (
    fused_sigmoid_gating_delta_rule_update_decode_npu,
)
from sgl_kernel_npu.fla.l2norm import l2norm_fwd


def relative_l2(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def main():
    torch.manual_seed(42)
    npu = torch.device("npu:0")
    dtype = torch.bfloat16

    def rand(*shape):
        return torch.randn(shape).to(device=npu, dtype=dtype)

    num_key_heads, num_value_heads, head_dim = 16, 32, 128
    scale = head_dim**-0.5
    state_shape = (1, num_value_heads, head_dim, head_dim)
    a_log = rand(num_value_heads).float() - 3
    dt_bias = rand(num_value_heads).float()

    def chunk(q, k, v, a, b, state):
        g, beta = fused_gdn_gating_npu(a_log, a, b, dt_bias)
        return torch.ops.npu.chunk_gated_delta_rule(
            l2norm_fwd(q), l2norm_fwd(k), v, beta=beta, initial_state=state,
            actual_seq_lengths=torch.tensor([len(q)], dtype=torch.int32, device=npu),
            scale=scale, chunk_state=torch.empty_like(state), g=g.float(),
        )

    prefix = (
        rand(32, num_key_heads, head_dim), rand(32, num_key_heads, head_dim),
        rand(32, num_value_heads, head_dim), rand(32, num_value_heads),
        rand(32, num_value_heads),
    )
    _, state = chunk(*prefix, torch.zeros(state_shape, device=npu, dtype=dtype))
    inputs = (
        rand(1, num_key_heads, head_dim), rand(1, num_key_heads, head_dim),
        rand(1, num_value_heads, head_dim), rand(1, num_value_heads),
        rand(1, num_value_heads),
    )
    q, k, v, a, b = inputs
    reference_output, reference_state = chunk(*inputs, state.clone())
    results = {}
    for transpose in (False, True):
        decode_state = state.transpose(-2, -1).contiguous() if transpose else state.clone()
        output = fused_sigmoid_gating_delta_rule_update_decode_npu(
            A_log=a_log, a=a, dt_bias=dt_bias, softplus_beta=1.0, softplus_threshold=20.0,
            q=q.unsqueeze(0), k=k.unsqueeze(0), v=v.unsqueeze(0), b=b,
            initial_state_source=decode_state,
            initial_state_indices=torch.tensor([0], dtype=torch.int32, device=npu),
            scale=scale, use_qk_l2norm_in_kernel=True,
            cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=npu),
        )
        final_state = decode_state.transpose(-2, -1) if transpose else decode_state
        results["transpose" if transpose else "direct"] = {
            "output_relative_l2": relative_l2(output.squeeze(0), reference_output),
            "state_relative_l2": relative_l2(final_state, reference_state),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
