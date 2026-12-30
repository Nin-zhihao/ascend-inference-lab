"""Diagnostic-only checks of ordered routing, native dispatch and host waits."""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import time
from unittest.mock import patch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

from route_observer import RouteObserver
from w4_native_observer import W4NativeObserver


def fingerprint(tensor):
    import torch

    value = tensor.detach().cpu().contiguous()
    return dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest())


class W4G0Observer(RouteObserver, W4NativeObserver):
    def begin_w4_routing(self):
        assert not getattr(self, '_w4_route_hooks', ())
        self._w4_route_hooks = []
        rows = []

        def wrapper(name, method):
            original = method.apply

            def check(**kw):
                import torch

                routed = fingerprint(kw['topk_ids'])
                weights = fingerprint(kw['topk_weights'])
                runtime = getattr(method, 'runtime', None)
                row = dict(layer=name, logical_ids=routed, weights=weights)
                assert len(rows) < 1000, 'unexpected diagnostic workload'
                dispatches = []

                def wrap_dispatch(call):
                    def dispatch(fused_experts_input, **kwargs):
                        value = fused_experts_input
                        logical = value.topk_ids
                        path = 'stock'
                        if runtime is not None:
                            residency = method.residency
                            if value.layer is runtime.fallback:
                                assert runtime.fallback_valid and runtime.fallback_layer is residency
                                assert set(logical.cpu().reshape(-1).tolist()) <= runtime.fallback_experts
                                path = 'fallback'
                            else:
                                assert value.layer is residency.owner
                                owners = residency.slots.owners
                                physical = logical.cpu()
                                picked = [owners[i] for i in physical.reshape(-1).tolist()]
                                logical = torch.tensor(picked, dtype=physical.dtype).reshape_as(physical)
                                path = 'slot'
                        assert fingerprint(logical) == routed, (name, path, 'ordered expert IDs')
                        assert fingerprint(value.topk_weights) == weights, (name, path, 'ordered router weights')
                        dispatches.append(path)
                        return call(fused_experts_input, **kwargs)
                    return dispatch

                from contextlib import ExitStack
                with ExitStack() as stack:
                    objects = [_EXTRA_CTX.moe_comm_method]
                    if runtime is not None and method.slot_comm is not objects[0]:
                        objects.append(method.slot_comm)
                    for comm in objects:
                        stack.enter_context(patch.object(comm, 'fused_experts', wrap_dispatch(comm.fused_experts)))
                    result = original(**kw)
                assert len(dispatches) == 1, (name, dispatches)
                row['path'] = dispatches[0]
                rows.append(row)
                return result

            return check

        for name, layer in self.model_runner.model.named_modules():
            method = getattr(layer, 'quant_method', None)
            scheme = getattr(method, 'quant_method', None)
            if type(scheme).__name__ != 'AscendW4A8DynamicFusedMoEMethod':
                continue
            self._w4_route_hooks.append((method, method.apply))
            method.apply = wrapper(name, method)
        assert len(self._w4_route_hooks) == 40
        self._w4_route_rows = rows
        return {'armed': len(self._w4_route_hooks)}

    def end_w4_routing(self):
        for method, original in self._w4_route_hooks:
            method.apply = original
        self._w4_route_hooks.clear()
        rows, self._w4_route_rows = self._w4_route_rows, []
        return {'rows': rows}

    def begin_w4_timing(self):
        runtime = self._route_runtime()
        assert not hasattr(self, '_w4_saved_trace')
        self._w4_saved_trace = runtime.trace
        samples = defaultdict(list)

        @contextmanager
        def trace(name):
            start = time.perf_counter_ns()
            try:
                yield
            finally:
                samples[name].append(time.perf_counter_ns() - start)

        runtime.trace = trace
        self._w4_samples = samples
        return {'armed': True}

    def end_w4_timing(self):
        self._route_runtime().trace = self._w4_saved_trace
        del self._w4_saved_trace
        samples, self._w4_samples = self._w4_samples, None
        return dict(samples_ns=dict(samples), timing='host elapsed; scopes can nest')
