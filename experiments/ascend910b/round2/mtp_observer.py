"""Capture eager MTP verify/draft routing and committed rollback state."""
from functools import wraps

from graph_observer import GraphObserver
from piecewise_observer import fingerprint
from route_observer import RouteObserver
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts


def host(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().tolist()
    if hasattr(value, 'tolist'):
        return value.tolist()
    return list(value)


class MTPObserver(GraphObserver, RouteObserver):
    def begin_mtp_probe(self, capture_routes=True):
        runner = self.model_runner
        assert type(runner.speculator).__name__ == 'AscendMTPSpeculator'
        assert not getattr(self, '_mtp_hooks', None)
        self._mtp_hooks, self._mtp_steps, self._mtp_routes = [], [], []
        self._mtp_pending = None
        graph = self.begin_graph_trace()
        sample = runner.sample
        postprocess = runner.postprocess_sampled
        propose = runner.speculator.propose

        def add(obj, name, new):
            self._mtp_hooks.append((obj, name, getattr(obj, name)))
            setattr(obj, name, new)

        @wraps(sample)
        def sample_probe(states, batch, grammar):
            assert self._mtp_pending is None
            n = batch.num_reqs
            active = batch.idx_mapping[:n]
            step = dict(index=len(self._mtp_steps), width=host(batch.query_start_loc_np[:n + 1]),
                        input=host(batch.input_ids[:batch.num_tokens]), positions=host(batch.positions[:batch.num_tokens]),
                        prefill=host(batch.is_prefilling_np[:n]), n=n,
                        computed_before=host(runner.req_states.num_computed_tokens.gpu[active]),
                        total_before=host(runner.req_states.total_len.gpu[active]))
            result = sample(states, batch, grammar)
            _, num_sampled, num_rejected = result
            step.update(sampled=host(num_sampled[:n]), rejected=host(num_rejected[:n]))
            self._mtp_pending = step, active
            return result

        @wraps(postprocess)
        def post_probe(indices, tokens, sampled, rejected, query_start_loc=None):
            assert self._mtp_pending is not None
            step, active = self._mtp_pending
            result = postprocess(indices, tokens, sampled, rejected, query_start_loc)
            n = step['n']
            saved = runner.req_states.last_sampled_tokens
            step.update(computed_after=host(runner.req_states.num_computed_tokens.gpu[active]),
                        total_after=host(runner.req_states.total_len.gpu[active]),
                        committed=[ids[:count] for ids, count in zip(host(tokens[:n]), step['sampled'], strict=True)],
                        last_sampled=host(saved[active]),
                        mamba_accepted=host(runner.model_state.num_accepted_tokens_gpu[active]))
            return result

        @wraps(propose)
        def propose_probe(*args, **kwargs):
            assert self._mtp_pending is not None
            step, _ = self._mtp_pending
            result = propose(*args, **kwargs)
            step['next_draft_ids'] = host(result[:step['n']])
            self._mtp_steps.append(step)
            self._mtp_pending = None
            return result

        add(runner, 'sample', sample_probe)
        add(runner, 'postprocess_sampled', post_probe)
        add(runner.speculator, 'propose', propose_probe)
        layer_counts = {}
        if capture_routes:
            for stage, model in (('verify', runner.model), ('draft', runner.speculator.model)):
                seen = set()
                for name, layer in model.named_modules():
                    method = getattr(layer, 'quant_method', None)
                    if not callable(getattr(method, 'apply', None)) or not isinstance(layer, AscendRoutedExperts) or id(method) in seen:
                        continue
                    seen.add(id(method))
                    original = method.apply

                    def observe(layer, x, topk_weights, topk_ids, *args, original=original, stage=stage, name=name, **kwargs):
                        self._mtp_routes.append(dict(step=len(self._mtp_steps), stage=stage, layer=name,
                                                     ids=fingerprint(topk_ids), weights=fingerprint(topk_weights)))
                        return original(layer, x, topk_weights, topk_ids, *args, **kwargs)

                    add(method, 'apply', observe)
                layer_counts[stage] = len(seen)
            assert layer_counts == {'verify': 40, 'draft': 1}, layer_counts
        return dict(graph=graph, kv=self.describe_frozen_kv(), routed_layers=layer_counts)

    def end_mtp_probe(self):
        for obj, name, original in reversed(self._mtp_hooks):
            setattr(obj, name, original)
        self._mtp_hooks.clear()
        return dict(steps=self._mtp_steps, routes=self._mtp_routes, graph=self.end_graph_trace(),
                    complete=self._mtp_pending is None)
