import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def load_prefetch():
    path = (Path(__file__).resolve().parents[3] / 'references/vllm-ascend-v030'
            / 'vllm_ascend/expert_offload/prefetch.py')
    spec = importlib.util.spec_from_file_location('test_prefetch_impl', path)
    module = importlib.util.module_from_spec(spec)
    torch = SimpleNamespace(npu=SimpleNamespace(Event=object, Stream=object), uint8=None,
                            empty=lambda *_args, **_kwargs: None)
    with patch.dict(sys.modules, {'torch': torch, spec.name: module,
                                  'vllm_ascend.expert_offload.storage': SimpleNamespace(
                                      ACL_MEMCPY_HOST_TO_DEVICE=1, tensor_layout=None)}):
        spec.loader.exec_module(module)
    return module


class Event:
    def __init__(self, ready):
        self.ready = ready

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True


class PrefetchTests(unittest.TestCase):
    def test_resolves_only_real_routes_and_keeps_terminal_categories(self):
        module = load_prefetch()
        state = module.ExpertLookahead(128)
        owner = SimpleNamespace(slots=SimpleNamespace(owners=[None]))

        def submit(expert, ready):
            state.pending = module.PendingCopy(owner, expert, 0, Event(ready))
            state.prefetched += 1
            state.bytes += 128

        submit(1, True)
        state.resolve(object(), {1})  # A different layer cannot consume.
        self.assertIsNone(owner.slots.owners[0])
        state.resolve(owner, {1})
        self.assertEqual(owner.slots.owners[0], 1)
        submit(2, False)
        state.resolve(owner, {2})
        self.assertEqual(owner.slots.owners[0], 2)
        submit(3, True)
        state.resolve(owner, {2})
        submit(4, True)
        state.close()
        stats = state.snapshot()
        self.assertEqual((stats['on_time'], stats['late'], stats['incorrect_or_unused'], stats['cancelled']), (1, 1, 1, 1))
        self.assertEqual(stats['scheduled'], stats['useful'] + stats['wasted'])
        self.assertEqual(stats['bytes'], 512)
        self.assertFalse(stats['pending'])
