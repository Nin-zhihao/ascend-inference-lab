"""Build the 5.2 probe overlay with a fixed-output routed MoE eager break."""
import argparse
from pathlib import Path


GUARD = '''        graph = getattr(vllm_config.compilation_config, "cudagraph_mode", None)
        piecewise_probe = (not model.enforce_eager and getattr(graph, "name", None) == "PIECEWISE"
                           and os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") == "1"
                           and os.environ.get("STRATA_PIECEWISE_DIAGNOSTIC") == "1"
                           and self.policy == "cache" and self.fallback_mode == "demand"
                           and not (vllm_config.additional_config or {}).get("multistream_overlap_shared_expert"))
        if not vllm_config.use_v2_model_runner or (not model.enforce_eager and not piecewise_probe):
            errors.append("MRV2 eager or the isolated PIECEWISE probe is required")'''


SEAM = '''    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config import CUDAGraphMode
        mode = get_forward_context().cudagraph_runtime_mode
        if mode is CUDAGraphMode.FULL:
            raise RuntimeError("FULL cannot capture host expert residency")
        capture = BreakableCUDAGraphCapture.current()
        if capture is None:
            return self._apply_exact(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        if mode is not CUDAGraphMode.PIECEWISE or not capture._capturing:
            raise RuntimeError("offload requires an active PIECEWISE boundary")
        out = torch.empty_like(x)
        # Separate compile/graph tensor dependencies from mutable layer fields.
        result = self._apply_break(layer, x, topk_weights, topk_ids, layer.ascend_pertoken_scale,
                                   layer.ascend_mc2_mask, out)
        return dataclasses.replace(result, routed_out=out)

    @eager_break_during_capture
    def _apply_break(self, layer, x, topk_weights, topk_ids, scale, mask, out):
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult
        if BreakableCUDAGraphCapture.current() is not None:
            # Bulk startup capture has recorded but not executed the upstream
            # router segment. Never use its data to mutate expert residency.
            # Replay has no TLS capture and always executes full demand below.
            out.zero_()
            return FusedExpertsResult(routed_out=out)
        old_scale, old_mask = layer.ascend_pertoken_scale, layer.ascend_mc2_mask
        try:
            layer.ascend_pertoken_scale, layer.ascend_mc2_mask = scale, mask
            result = self._apply_exact(layer, x, topk_weights, topk_ids)
            assert result.routed_out.shape == out.shape and result.routed_out.dtype == out.dtype
            out.copy_(result.routed_out)
            return result
        finally:
            layer.ascend_pertoken_scale, layer.ascend_mc2_mask = old_scale, old_mask

    def _apply_exact(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):'''


def replace_once(path, before, after):
    source = path.read_text(encoding='utf-8')
    if source.count(before) != 1:
        raise ValueError(f'expected exactly one source anchor in {path}: {before}')
    path.write_text(source.replace(before, after), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('overlay', type=Path)
    dst = p.parse_args().overlay / 'expert_offload'
    replace_once(dst / 'config.py', 'from dataclasses import dataclass',
                 'from dataclasses import dataclass\nimport os')
    replace_once(dst / 'config.py', '''        if not vllm_config.use_v2_model_runner or not model.enforce_eager:
            errors.append("MRV2 eager is required")''', GUARD)
    replace_once(dst / 'binding.py', 'from vllm.config import get_current_vllm_config_or_none',
                 'from vllm.compilation.breakable_cudagraph import eager_break_during_capture\n'
                 'from vllm.config import get_current_vllm_config_or_none')
    replace_once(dst / 'binding.py', SEAM.splitlines()[0], SEAM)


if __name__ == '__main__':
    main()
