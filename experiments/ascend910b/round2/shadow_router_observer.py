"""Measure next-layer router predictions in an eager worker, without changing residency."""
from time import perf_counter_ns, thread_time_ns

import torch
import torch.nn.functional as F

from route_observer import RouteObserver


class ShadowRouterObserver(RouteObserver):
    def begin_shadow(self):
        if getattr(self, '_shadow', None):
            raise RuntimeError('shadow already armed')
        runtime = self._route_runtime()
        assert runtime.lookahead is None and runtime.config.policy == 'cache'
        model = self.model_runner.model
        gates = {}
        for name, block in model.named_modules():
            experts = getattr(getattr(block, 'experts', None), 'routed_experts', None)
            method = getattr(experts, 'quant_method', None)
            if getattr(method, 'runtime', None) is not runtime or not hasattr(block, 'gate'):
                continue
            gate = block.gate
            weight = getattr(gate, 'weight_fp32', gate.weight)
            assert weight.shape == (256, 2048) and gate.bias is None
            gates[method.residency.index] = (method, weight.detach().cpu())
        assert sorted(gates) == list(range(len(runtime.layers))) and len(gates) == 40
        hooks, rows = [], []
        self._shadow = hooks, rows
        self._shadow_pending = None

        def wrap(index, original):
            def trace(layer, x, topk_weights, topk_ids, prefill, phase):
                pending, self._shadow_pending = self._shadow_pending, None
                if prefill:
                    return original(layer, x, topk_weights, topk_ids, prefill, phase)
                owner = runtime.layers[index]
                actual = topk_ids.detach().cpu()
                demand = set(actual.flatten().tolist())
                misses = demand - set(owner.slots.owners) if len(demand) <= runtime.config.slots else set()
                if pending is not None:
                    assert pending['next_layer'] == index and pending['tokens'] == len(x)
                    pending.update(demand=sorted(demand), misses=sorted(misses),
                                   route_rows=actual.tolist(), fallback=len(demand) > runtime.config.slots,
                                   next_resident=sorted(e for e in owner.slots.owners if e is not None))
                    rows.append(pending)
                if index + 1 < len(gates):
                    start = perf_counter_ns()
                    host = x.detach().cpu()
                    d2h_ns = perf_counter_ns() - start
                    weight = gates[index + 1][1]
                    cpu_start, wall_start = thread_time_ns(), perf_counter_ns()
                    logits = F.linear(host.float(), weight.float()).to(weight.dtype)
                    prediction = logits.topk(actual.shape[1], dim=-1).indices.tolist()
                    router_cpu = thread_time_ns() - cpu_start
                    router_wall = perf_counter_ns() - wall_start
                    # Same-input router check is outside the timed prediction.
                    current_weight = gates[index][1]
                    control = F.linear(host.float(), current_weight.float()).to(current_weight.dtype)
                    control = control.topk(actual.shape[1], dim=-1).indices.tolist()
                    control_hits = sum(len(set(a) & set(b)) for a, b in zip(control, actual.tolist()))
                    self._shadow_pending = dict(next_layer=index + 1, tokens=len(x), predicted=prediction,
                                                control_hits=control_hits, control_routes=actual.numel(),
                                                router_cpu_ns=router_cpu, router_wall_ns=router_wall,
                                                activation_d2h_ns=d2h_ns, expert_bytes=owner.store.expert_bytes)
                t0 = perf_counter_ns()
                before = runtime.stats['h2d_bytes']
                result = original(layer, x, topk_weights, topk_ids, prefill, phase)
                if self._shadow_pending is not None:
                    self._shadow_pending['previous_expert_path_ns'] = perf_counter_ns() - t0
                if pending is not None:
                    pending['actual_h2d_bytes'] = runtime.stats['h2d_bytes'] - before
                return result
            return trace

        for index, (method, _) in gates.items():
            original = method._apply_resident
            hooks.append((method, original))
            method._apply_resident = wrap(index, original)
        return dict(armed=len(hooks), cpu_threads=torch.get_num_threads())

    def end_shadow(self):
        hooks, rows = self._shadow
        for method, original in hooks:
            method._apply_resident = original
        self._shadow = self._shadow_pending = None
        return dict(rows=rows, no_speculative_transfer=True)
