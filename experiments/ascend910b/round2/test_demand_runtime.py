"""Exercise the actual fallback branch with a fake transfer backend."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as Attrs
import unittest
from unittest.mock import patch


EXPERTS = (Path(__file__).resolve().parents[3] / 'references/vllm-ascend-v030'
           / 'vllm_ascend/expert_offload')


def load(name):
    spec = importlib.util.spec_from_file_location('test_runtime_' + name, EXPERTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime(mode):
    offload = 'vllm_ascend.expert_offload.'
    modules = {
        'torch': Attrs(), 'torch_npu': Attrs(),
        'vllm.config': Attrs(get_current_vllm_config_or_none=lambda: None),
        'vllm.forward_context': Attrs(get_forward_context=None),
        'vllm_ascend.ascend_forward_context': Attrs(_EXTRA_CTX=None, MoECommType=None),
        offload + 'fallback': load('fallback'),
        offload + 'schemes': load('schemes'),
        offload + 'prefetch': Attrs(ExpertLookahead=None),
        offload + 'slots': Attrs(SynchronousExpertSlots=None),
        offload + 'storage': Attrs(FIELDS=(), HostExpertStore=None, tensor_layout=None),
        'vllm_ascend.ops.fused_moe.dataclass.fused_experts': Attrs(build_fused_experts_input=None),
        'vllm_ascend.ops.fused_moe.moe_comm_method': Attrs(AllGatherCommImpl=None),
        'vllm_ascend.quantization.method_adapters': Attrs(AscendFusedMoEMethod=object),
        'vllm_ascend.quantization.quant_type': Attrs(QuantType=None),
    }
    with patch.dict(sys.modules, modules):
        return load('binding').RoutedExpertRuntime(Attrs(fallback_mode=mode, slots=2, policy='cache'))


class Routes:
    def __init__(self, *ids):
        self.ids = ids

    def detach(self):
        return self

    cpu = detach

    def reshape(self, _shape):
        return self

    def tolist(self):
        return list(self.ids)


class Store:
    def __init__(self):
        self.copies = []
        self.fail = False

    def copy_runs(self, _, runs, *, small_fields):
        self.copies.append((runs, small_fields))
        if self.fail:
            raise RuntimeError('injected transfer error')
        return sum(end - start for start, end in runs) * 8, len(runs)


class RuntimeFallbackTests(unittest.TestCase):
    def test_over_capacity_preserves_logical_ids_and_uses_one_full_index_pool(self):
        state = runtime('demand')
        layer = Attrs(count=8, store=Store())
        route = Routes(2, 7, 5, 7)
        result = state.select(layer, route, False, 'decode')
        self.assertEqual(result, (state.fallback, route, 8))
        self.assertEqual(layer.store.copies, [([(2, 3), (5, 6), (7, 8)], 'selected')])
        self.assertEqual(state.stats['fallback_rows_loaded'], 3)
        self.assertEqual(state.stats['h2d_bytes'], 24)

    def test_owner_change_reset_and_failure_force_reload(self):
        state = runtime('demand_small_coalesced')
        a, b = (Attrs(count=8, store=Store()) for _ in range(2))
        route = Routes(1, 3, 1)
        state.select(a, route, True, 'prefill')
        state.select(a, route, True, 'mixed')
        self.assertEqual(a.store.copies, [([(1, 2), (3, 4)], 'load_all')])
        state.select(a, Routes(1, 2), True, 'mixed')
        self.assertEqual(a.store.copies[-1], ([(2, 3)], 'reuse_all'))
        state.select(b, route, True, 'mixed')
        self.assertEqual(b.store.copies, [([(1, 2), (3, 4)], 'load_all')])
        b.store.fail = True
        with self.assertRaises(RuntimeError):
            state.select(b, Routes(1, 6), True, 'mixed')
        self.assertFalse(state.fallback_valid)
        self.assertEqual(state.fallback_experts, set())
        b.store.fail = False
        state.select(b, route, True, 'prefill')
        self.assertEqual(b.store.copies[-1], ([(1, 2), (3, 4)], 'load_all'))
        state.fallback_valid = False  # The same invalidation used by the worker cache reset.
        state.select(b, route, True, 'prefill')
        self.assertEqual(b.store.copies[-2:], [([(1, 2), (3, 4)], 'load_all')] * 2)
