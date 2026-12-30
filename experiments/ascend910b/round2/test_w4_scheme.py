import dataclasses
from types import SimpleNamespace
import unittest

from test_demand_runtime import load


class W4SchemeTests(unittest.TestCase):
    def test_verified_layout_accepts_only_exact_native_metadata(self):
        adapter = load('schemes')
        layout = {n: SimpleNamespace(row_bytes=b, shape=s, dtype=d, format=f)
                  for n, (b, s, d, f) in adapter.W4_LAYOUTS.items()}
        self.assertEqual(sum(v.row_bytes for v in layout.values()), 1609728)
        adapter.validate_w4_layouts(layout)
        layout['w2_weight'].format = 2
        with self.assertRaisesRegex(ValueError, 'unvalidated ModelSlim packed'):
            adapter.validate_w4_layouts(layout)

    def test_w4_is_explicit_and_does_not_allow_unverified_prediction(self):
        config = load('config').RoutedExpertOffloadConfig
        kwargs = dict(runtime_name='Ascend910B4-1', experts=256, hidden_size=2048, intermediate_size=512)
        default = config(enabled=True)
        w4 = 'AscendW4A8DynamicFusedMoEMethod'
        default.validate_layer(scheme_name='AscendW8A8DynamicFusedMoEMethod', **kwargs)
        with self.assertRaises(ValueError):
            default.validate_layer(scheme_name=w4, **kwargs)
        selected = dataclasses.replace(default, expert_scheme='W4A8_DYNAMIC')
        selected.validate_layer(scheme_name=w4, **kwargs)
        with self.assertRaises(ValueError):
            dataclasses.replace(selected, policy='prefetch')
        with self.assertRaises(ValueError):
            selected.validate_layer(scheme_name=w4, **dict(kwargs, runtime_name='Ascend950'))
