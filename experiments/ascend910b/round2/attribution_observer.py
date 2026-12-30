"""Opt-in MRV2 worker instrumentation for the migration attribution experiments."""

import hashlib
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from kv_observer import KVObserver


def fingerprint(tensor):
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


class AttributionObserver(KVObserver):
    def allocator_sample(self, reset=False):
        if reset:
            torch.npu.reset_peak_memory_stats()
        return {
            "current": torch.npu.memory_allocated(),
            "reserved": torch.npu.memory_reserved(),
            "peak": torch.npu.max_memory_allocated(),
            "reserved_peak": torch.npu.max_memory_reserved(),
        }

    def configure_d2d(self, enabled, verify=False):
        from fallback_d2d_probe import install

        if getattr(self, "_d2d_hooks", None):
            self._d2d_hooks.close()
            self._d2d_hooks = None
        previous = getattr(self, "_d2d_stats", {})
        self._d2d_stats = {"d2d_bytes": 0, "d2d_calls": 0, "verified_fields": 0}
        if enabled:
            runtimes = {
                m.quant_method.runtime
                for m in self.model_runner.model.modules()
                if getattr(getattr(m, "quant_method", None), "residency", None)
                is not None
            }
            (runtime,) = runtimes
            self._d2d_hooks = install(runtime, self._d2d_stats, verify)
        return previous

    def test_d2d_invalidation(self):
        from concurrent.futures import CancelledError

        from vllm_ascend.expert_offload import storage

        runtimes = {
            m.quant_method.runtime
            for m in self.model_runner.model.modules()
            if getattr(getattr(m, "quant_method", None), "residency", None) is not None
        }
        (runtime,) = runtimes
        assert self._d2d_hooks and len(runtime.layers) == 40
        original = storage.acl_copy
        checks = []
        for res, error in zip(runtime.layers, (RuntimeError, CancelledError)):
            expert = next(e for e in res.slots.owners if e is not None)
            ids = torch.tensor([[expert]], dtype=torch.int32, device="npu")
            calls = 0

            def interrupt(dst, src, count, direction, *, injected_error=error):
                nonlocal calls
                if direction == 3:
                    calls += 1
                    if calls == 2:
                        raise injected_error("diagnostic interruption")
                return original(dst, src, count, direction)

            try:
                with patch.object(storage, "acl_copy", interrupt):
                    runtime.select(res, ids, True, "prefill")
            except (RuntimeError, CancelledError) as caught:
                assert (
                    type(caught) is error and str(caught) == "diagnostic interruption"
                )
            else:
                raise AssertionError("injection did not fire")
            assert (
                calls == 2
                and not runtime.fallback_valid
                and not runtime.fallback_experts
            )
            runtime.select(res, ids, True, "prefill")
            assert (
                runtime.fallback_valid
                and runtime.fallback_layer is res
                and runtime.fallback_experts == {expert}
            )
            for name, layout in res.store.layouts.items():
                data = torch.empty(layout.row_bytes, dtype=torch.uint8, pin_memory=True)
                address = (
                    getattr(runtime.fallback, name).data_ptr()
                    + expert * layout.row_bytes
                )
                original(data.data_ptr(), address, layout.row_bytes, 2)
                assert torch.equal(data, res.store.buffers[name][expert])
            checks.append(
                {
                    "layer": res.index,
                    "expert": expert,
                    "exception": error.__name__,
                    "fields": len(res.store.layouts),
                }
            )
        return {"checks": checks}

    def begin_attribution(self, mode):
        assert mode in ("parity", "state", "traffic", "schedule") and not getattr(
            self, "_attribution", None
        )
        runner = self.model_runner
        hooks = ExitStack()
        self._attribution = hooks
        self._steps = []
        prepare = runner.prepare_inputs

        if mode == "traffic":
            execute = runner.execute_model
            sample = runner.sample_tokens

            def timed_execute(*args, **kwargs):
                self._execute_start_ns = time.perf_counter_ns()
                return execute(*args, **kwargs)

            def timed_sample(*args, **kwargs):
                result = sample(*args, **kwargs)
                self._steps[-1]["worker_end_ns"] = time.perf_counter_ns()
                return result

            hooks.enter_context(patch.object(runner, "execute_model", timed_execute))
            hooks.enter_context(patch.object(runner, "sample_tokens", timed_sample))

        def prepare_inputs(*args, **kwargs):
            batch = prepare(*args, **kwargs)
            step = {
                "lengths": batch.num_scheduled_tokens.tolist(),
                "rows": list(batch.req_ids),
                "layers": [],
                "start_ns": time.perf_counter_ns(),
            }
            if mode in ("parity", "state"):
                step.update(
                    inputs=batch.input_ids.cpu().tolist(),
                    positions=batch.positions.cpu().tolist(),
                )
            if mode == "traffic":
                step["worker_start_ns"] = self._execute_start_ns
            self._steps.append(step)
            return batch

        hooks.enter_context(patch.object(runner, "prepare_inputs", prepare_inputs))
        logits = runner.model.compute_logits

        def compute_logits(*args, **kwargs):
            result = logits(*args, **kwargs)
            step = self._steps[-1]
            if mode in ("parity", "state"):
                v, i = result.float().topk(2)
                step.update(
                    top_ids=i.cpu().tolist(),
                    top_values=v.cpu().tolist(),
                    logits=fingerprint(result),
                )
            step["end_logits_ns"] = time.perf_counter_ns()
            return result

        hooks.enter_context(
            patch.object(runner.model, "compute_logits", compute_logits)
        )
        methods = [
            m.quant_method
            for m in runner.model.modules()
            if type(
                getattr(getattr(m, "quant_method", None), "quant_method", None)
            ).__name__
            == "AscendW4A8DynamicFusedMoEMethod"
        ]
        assert len(methods) == 40
        if mode in ("parity", "state"):
            for index, method in enumerate(methods):
                hooks.enter_context(
                    patch.object(
                        method,
                        "apply",
                        self._watch_layer(method, index, mode == "state"),
                    )
                )
        elif mode == "traffic":
            self._watch_traffic(methods[0].runtime, hooks)
        return {"layers": len(methods)}

    def _watch_layer(self, method, index, capture_state):
        apply = method.apply

        def observe(layer, x, topk_weights, topk_ids, **kwargs):
            row = {
                "layer": index,
                "x": fingerprint(x),
                "ids": fingerprint(topk_ids),
                "weights": fingerprint(topk_weights),
            }
            if capture_state:
                from vllm.forward_context import get_forward_context

                context = get_forward_context()
                prefix = layer.layer_name.split(".mlp.")[0]
                metadata = context.attn_metadata
                if isinstance(metadata, list):
                    metadata = metadata[0]
                names = [name for name in metadata if name.startswith(prefix + ".")]
                assert len(names) == 1, (prefix, names)
                name = names[0]
                meta = metadata[name]
                cache = self.model_runner.compilation_config.static_forward_context[
                    name
                ].kv_cache
                step = self._steps[-1]
                if name.endswith(".linear_attn"):
                    indices = meta.non_spec_state_indices_tensor[
                        : len(step["rows"])
                    ].long()
                    assert bool((indices >= 0).all())
                    row["state"] = [
                        fingerprint(view.index_select(0, indices)) for view in cache
                    ]
                else:
                    # Hash exactly the written token rows, including K and V; exclude stale padding.
                    slots = meta.slot_mapping[: sum(step["lengths"])].long()
                    assert bool((slots >= 0).all())
                    row["state"] = [
                        fingerprint(view[slots // view.shape[1], slots % view.shape[1]])
                        for view in cache
                    ]
            runtime = getattr(method, "runtime", None)
            if runtime:
                select = runtime.select

                def checked(*args):
                    owner, physical, count = select(*args)
                    if owner is runtime.fallback:
                        row["slot_ok"] = (
                            torch.equal(physical, topk_ids)
                            and set(physical.cpu().flatten().tolist())
                            <= runtime.fallback_experts
                        )
                    else:
                        lookup = torch.tensor(
                            [
                                i if i is not None else -1
                                for i in method.residency.slots.owners
                            ]
                        )
                        row["slot_ok"] = torch.equal(
                            lookup[physical.cpu().long()], topk_ids.cpu()
                        )
                    return owner, physical, count

                with patch.object(runtime, "select", checked):
                    result = apply(layer, x, topk_weights, topk_ids, **kwargs)
            else:
                result = apply(layer, x, topk_weights, topk_ids, **kwargs)
            row["moe"] = fingerprint(result.routed_out)
            self._steps[-1]["layers"].append(row)
            return result

        return observe

    def _watch_traffic(self, runtime, hooks):
        select = runtime.select
        active = {}
        events = []
        self._timing_events = events
        from vllm_ascend.expert_offload import storage

        copy = storage.acl_copy

        def count_copy(dst, src, count, direction):
            start = time.perf_counter_ns()
            result = copy(dst, src, count, direction)
            active["acl_copy_ns"] = (
                active.get("acl_copy_ns", 0) + time.perf_counter_ns() - start
            )
            elapsed_key = "copy_ns_direction_" + str(direction)
            active[elapsed_key] = (
                active.get(elapsed_key, 0) + time.perf_counter_ns() - start
            )
            active["copy_calls"] = active.get("copy_calls", 0) + 1
            key = "direction_" + str(direction)
            active[key] = active.get(key, 0) + count
            return result

        hooks.enter_context(patch.object(storage, "acl_copy", count_copy))

        def selected(res, ids, prefill, phase):
            before = runtime.stats.copy()
            active.update(
                layer=res.index, phase=phase, expert_bytes=res.store.expert_bytes
            )
            result = select(res, ids, prefill, phase)
            for key in (
                "fallback_h2d_bytes",
                "slot_h2d_bytes",
                "fallback_copy_calls",
                "fallback_rows_loaded",
                "misses",
            ):
                active[key] = runtime.stats[key] - before[key]
            return result

        def routes(res, phase, ids, fallback):
            need = set(ids)
            if runtime.fallback_valid and runtime.fallback_layer is res:
                need -= runtime.fallback_experts
            active["reusable_bytes"] = (
                len(need.intersection(res.slots.owners)) * res.store.expert_bytes
                if fallback
                else 0
            )

        @contextmanager
        def trace(label):
            outer = label in ("prefill", "decode")
            if outer:
                active.clear()
                active["layer_start_ns"] = time.perf_counter_ns()
            timed = label in ("native_moe", "fallback_h2d", "host_slot_stage")
            if timed:
                begin = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                begin.record()
            start = time.perf_counter_ns()
            try:
                yield
            finally:
                key = label + "_ns"
                active[key] = active.get(key, 0) + time.perf_counter_ns() - start
                if timed:
                    end.record()
                    events.append(
                        (
                            len(self._steps) - 1,
                            len(self._steps[-1]["layers"]),
                            label,
                            begin,
                            end,
                        )
                    )
                if outer:
                    active["layer_end_ns"] = time.perf_counter_ns()
                    self._steps[-1]["layers"].append(active.copy())

        hooks.enter_context(patch.object(runtime, "select", selected))
        hooks.enter_context(patch.object(runtime, "route_probe", routes))
        hooks.enter_context(patch.object(runtime, "trace", trace))

    def end_attribution(self):
        self._attribution.close()
        self._attribution = None
        if getattr(self, "_timing_events", None):
            torch.npu.synchronize()
            for step, layer, label, begin, end in self._timing_events:
                row = self._steps[step]["layers"][layer]
                key = label + "_stream_ms"
                row[key] = row.get(key, 0) + begin.elapsed_time(end)
            self._timing_events.clear()
        return {"steps": self._steps}
