"""Observe actual MRV2 dispatch and successful FULL replays by stage."""
from collections import Counter
from functools import wraps
from inspect import signature

from kv_observer import KVObserver


def as_int(value):
    return None if value is None else int(value)


def descriptor(desc):
    return (desc.cg_mode.name, as_int(desc.num_reqs), as_int(desc.num_tokens), as_int(desc.uniform_token_count))


class GraphObserver(KVObserver):
    def begin_graph_trace(self):
        if getattr(self, '_graph_hooks', None):
            raise RuntimeError('graph probe already armed')
        runner = self.model_runner
        self._graph_hooks = []
        self._graph_counts = Counter()
        draft = runner.speculator
        managers = dict(target=runner.cudagraph_manager,
                        draft_prefill=getattr(draft, 'prefill_cudagraph_manager', None),
                        draft_decode=getattr(draft, 'decode_cudagraph_manager', None))
        configuration = {}
        for stage, manager in managers.items():
            if manager is None:
                configuration[stage] = None
                continue
            configuration[stage] = dict(mode=manager.cudagraph_mode.name,
                                        captured=[descriptor(d) for d in manager.graphs],
                                        planned=[descriptor(d) for ds in manager._capture_descs.values() for d in ds])
            self._graph_hooks.append((manager, manager.dispatch, manager.run_fullgraph))
            manager.dispatch = self._watch_dispatch(stage, manager.dispatch)
            manager.run_fullgraph = self._watch_replay(stage, manager.run_fullgraph)
        return dict(managers=configuration, runner=type(runner).__name__, speculator=type(draft).__name__)

    def _watch_dispatch(self, stage, original):
        call_signature = signature(original)

        @wraps(original)
        def watch(*args, **kwargs):
            actual = call_signature.bind(*args, **kwargs).arguments
            chosen = original(*args, **kwargs)
            self._graph_counts[(stage, 'dispatch', int(actual['num_reqs']), int(actual['num_tokens']),
                               as_int(actual.get('uniform_token_count')), *descriptor(chosen))] += 1
            return chosen

        return watch

    def _watch_replay(self, stage, original):
        @wraps(original)
        def watch(desc):
            result = original(desc)
            self._graph_counts[(stage, 'replay', None, None, None, *descriptor(desc))] += 1
            return result

        return watch

    def end_graph_trace(self):
        for manager, dispatch, replay in self._graph_hooks:
            manager.dispatch, manager.run_fullgraph = dispatch, replay
        self._graph_hooks.clear()
        return {'rows': [dict(stage=k[0], event=k[1], actual_requests=k[2], actual_tokens=k[3],
                             actual_uniform=k[4], mode=k[5], capture_requests=k[6], capture_tokens=k[7],
                             capture_uniform=k[8], count=value)
                         for k, value in self._graph_counts.items()]}
