"""Opt-in observations in the isolated worker; no tracing during timed cells."""
from collections import Counter
import json
from pathlib import Path

from kv_observer import KVObserver


class RouteObserver(KVObserver):
    def _route_runtime(self):
        runtimes = {id(m.quant_method.runtime): m.quant_method.runtime
                    for m in self.model_runner.model.modules()
                    if getattr(getattr(m, 'quant_method', None), 'residency', None) is not None}
        if len(runtimes) != 1:
            raise RuntimeError('expected exactly one routed-expert runtime')
        return next(iter(runtimes.values()))

    def describe_routed_offload(self):
        result = super().describe_routed_offload()
        runtime = self._route_runtime()
        summary = result['runtimes'][0]
        prefetch = runtime.lookahead.snapshot() if runtime.lookahead is not None else None
        summary['prefetch'] = prefetch
        summary['transfer_breakdown'] = dict(demand_h2d=runtime.stats['h2d_bytes'], demand_d2d=0,
                                             speculative_h2d=0 if prefetch is None else prefetch['bytes'],
                                             speculative_failed_h2d=0 if prefetch is None else prefetch['failed_h2d_bytes'],
                                             speculative_d2d=0)
        return result

    def begin_route_trace(self, label):
        runtime = self._route_runtime()
        if not label.replace('-', '').isalnum() or runtime.route_probe is not None:
            raise ValueError('invalid route trace label or active trace')
        self._route_stream = Path(f'/experiment/evidence/{label}-routes.jsonl').open('x', buffering=1)

        def emit(residency, phase, routes, fallback):
            counts = Counter(routes)
            ids = sorted(counts)
            row = dict(layer=residency.index, phase=phase, num_experts=residency.count,
                       expert_bytes=residency.store.expert_bytes, fallback=fallback,
                       experts=ids, multiplicities=[counts[i] for i in ids])
            self._route_stream.write(json.dumps(row, separators=(',', ':')) + '\n')

        runtime.route_probe = emit
        return {'route_trace_armed': label}

    def end_route_trace(self):
        self._route_runtime().route_probe = None
        self._route_stream.close()
        return {'route_trace_closed': True}
