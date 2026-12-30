"""Observe actual breakable graph replays and exact demand during the same request."""
from collections import Counter
import hashlib

from graph_observer import GraphObserver
from route_observer import RouteObserver


def fingerprint(tensor):
    import torch

    value = tensor.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest())


class EagerRouteReference(RouteObserver):
    def begin_eager_route_reference(self):
        assert not getattr(self, '_ordered_hooks', None)
        self._ordered_hooks, self._ordered_rows = [], []
        for _, layer in self.model_runner.model.named_modules():
            method = getattr(layer, 'quant_method', None)
            if type(getattr(method, 'quant_method', None)).__name__ != 'AscendW4A8DynamicFusedMoEMethod':
                continue
            index = len(self._ordered_hooks)
            original = method.apply
            self._ordered_hooks.append((method, original))

            def watch(layer, x, topk_weights, topk_ids, *args, original=original, index=index, **kwargs):
                self._ordered_rows.append(dict(layer=index, route_id_hash=fingerprint(topk_ids),
                                               route_weight_hash=fingerprint(topk_weights)))
                return original(layer, x, topk_weights, topk_ids, *args, **kwargs)

            method.apply = watch
        assert len(self._ordered_hooks) == 40
        return {'layers': len(self._ordered_hooks)}

    def end_eager_route_reference(self):
        for method, original in self._ordered_hooks:
            method.apply = original
        self._ordered_hooks.clear()
        return self._ordered_rows


class PiecewiseObserver(GraphObserver, RouteObserver):
    def begin_piecewise_probe(self):
        runner = self.model_runner
        manager = runner.cudagraph_manager
        config = self.begin_graph_trace()
        wrapper = manager.breakable_cg_runner
        if wrapper is None:
            self.end_graph_trace()
            raise RuntimeError('runner has no breakable graph wrapper')
        self._pw_calls = Counter()
        self._pw_descriptors = Counter()
        self._pw_routes = []
        self._pw_hooks = []
        self._pw_replaying = False
        self._pw_wrapper = wrapper, wrapper._replay
        self._pw_metadata = self.describe_frozen_kv()

        def replay(entry, args, kwargs):
            self._pw_replaying = True
            try:
                result = self._pw_wrapper[1](entry, args, kwargs)
                self._pw_calls['replays'] += 1
                desc = entry.batch_descriptor
                self._pw_descriptors[(int(desc.num_tokens), int(desc.num_reqs) if desc.num_reqs is not None else None,
                                      bool(desc.uniform))] += 1
                return result
            finally:
                self._pw_replaying = False

        wrapper._replay = replay
        for layer in runner.model.modules():
            method = getattr(layer, 'quant_method', None)
            if not hasattr(method, '_apply_exact'):
                continue
            original = method._apply_exact
            self._pw_hooks.append((method, original))
            method._apply_exact = self._observe_apply(method, original)
        return dict(graph=config, layers=len(self._pw_hooks), kv=self._pw_metadata)

    def _observe_apply(self, method, original):
        def observe(layer, x, weights, ids, *args):
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
            capture = BreakableCUDAGraphCapture.current()
            assert capture is None or not capture._capturing
            runtime = method.runtime
            before = dict(runtime.stats)
            seen_ids, seen_weights = ids.detach().cpu().tolist(), weights.detach().cpu().tolist()
            result = original(layer, x, weights, ids, *args)
            keys = ('slot_forwards', 'fallback_forwards', 'slot_h2d_bytes', 'fallback_h2d_bytes', 'misses', 'fallback_rows_loaded')
            delta = {key: runtime.stats[key] - before[key] for key in keys}
            size = method.residency.store.expert_bytes
            assert delta['slot_forwards'] + delta['fallback_forwards'] == 1
            assert delta['slot_h2d_bytes'] == delta['misses'] * size
            assert delta['fallback_h2d_bytes'] == delta['fallback_rows_loaded'] * size
            self._pw_routes.append(dict(replay=self._pw_replaying, layer=method.residency.index,
                                        ids=seen_ids, weights=seen_weights, stats=delta,
                                        route_id_hash=fingerprint(ids), route_weight_hash=fingerprint(weights)))
            return result
        return observe

    def end_piecewise_probe(self):
        for method, original in self._pw_hooks:
            method._apply_exact = original
        wrapper, original = self._pw_wrapper
        wrapper._replay = original
        return dict(replay=dict(self._pw_calls), graph=self.end_graph_trace(), routes=self._pw_routes,
                    replay_descriptors=[dict(tokens=t, requests=n, uniform=u, count=c)
                                        for (t, n, u), c in self._pw_descriptors.items()])
