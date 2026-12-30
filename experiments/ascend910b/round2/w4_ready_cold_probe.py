"""Single-layer W4 ready/cold A/B using the engine's native dispatch and combine."""
from statistics import median
import time
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm_ascend.expert_offload.fallback import fallback_runs
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather

from ready_cold_plan import partition_groups
from w4_copy_queue_probe import Queue, _jobs


def mlp(method, weights, hidden, scale, counts):
    inputs = SimpleNamespace(hidden_states=hidden, dynamic_scale=scale, layer=weights,
                             group_list=torch.tensor(counts, dtype=torch.int64, device='npu'),
                             group_list_type=1, activation=MoEActivation.SILU, swiglu_limit=0.0)
    activated, token_scale = method.apply_gmm1_act_quant(inputs)
    return method.apply_gmm2(inputs, activated, token_scale)


def grouped_mlp(method, weights, dispatched, part, group_count, positions):
    def gather(value):
        if value is None:
            return None
        slices = [value[start:end] for start, end in part.spans]
        return slices[0] if len(slices) == 1 else torch.cat(slices)

    counts = [0] * group_count
    for expert, count in zip(part.experts, part.group_counts):
        counts[positions.get(expert, expert)] = count
    return mlp(method, weights, gather(dispatched.hidden_states),
               gather(dispatched.dynamic_scale), counts)


def scatter(output, group_output, spans):
    offset = 0
    for start, end in spans:
        size = end - start
        output[start:end].copy_(group_output[offset:offset + size])
        offset += size
    assert offset == group_output.shape[0]


def measure(method, store, slots, fallback, full):
    queue = Queue()
    ready_stream = torch.npu.Stream()
    dispatcher = TokenDispatcherWithAllGather(top_k=8, num_experts=256, num_local_experts=256)
    ready_experts = [(i * 53) % 256 for i in range(96)]
    physical = {expert: slot for slot, expert in enumerate(ready_experts)}
    for expert, slot in physical.items():
        store.copy_expert(expert, slot, slots, 96)
    cases = {}
    for label, tokens, ids in (
        ('small_mixed', 64, ready_experts[:32] + [(i * 53) % 256 for i in range(96, 128)]),
        ('long_mixed', 4096, [(i * 53) % 256 for i in range(210)]),
        ('all_ready', 64, ready_experts),
        ('all_cold', 64, [(i * 53) % 256 for i in range(96, 192)]),
    ):
        generator = torch.Generator().manual_seed(238)
        x = torch.randn(tokens, 2048, generator=generator).to(device='npu', dtype=torch.bfloat16)
        groups = torch.tensor(ids, dtype=torch.int32)
        routes = groups[(torch.arange(tokens)[:, None] * 5 + torch.arange(8)) % len(ids)].npu()
        weights = torch.rand(tokens, 8, generator=generator)
        weights = (weights / weights.sum(dim=1, keepdims=True)).npu()
        fused = build_fused_experts_input(hidden_states=x, topk_ids=routes, topk_weights=weights,
                                         quant_type=method.quant_type, dynamic_eplb=False,
                                         is_per_channel_weight=True)
        dispatch_input = build_token_dispatch_input(fused_experts_input=fused)

        def run(kind):
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            start = time.perf_counter_ns()
            dispatched = dispatcher.token_dispatch(dispatch_input)
            assert dispatched.group_list_type == 1
            counts = dispatched.group_list.cpu().tolist()
            demanded = [i for i, count in enumerate(counts) if count]
            assert sum(counts) == tokens * 8
            stream = torch.npu.current_stream()
            copy_ns = ready_ns = cold_ns = scatter_ns = moved = calls = 0
            ready_device_ms = 0.0
            ready_active_at_copy_start = ready_complete_by_copy_return = False
            if kind in ('stock', 'sync'):
                layer = full
                if kind == 'sync':
                    copy_start = time.perf_counter_ns()
                    moved, calls = store.copy_runs(fallback, fallback_runs(demanded, set(), 256))
                    copy_ns = time.perf_counter_ns() - copy_start
                    layer = fallback
                gmm_start = time.perf_counter_ns()
                expanded = mlp(method, layer, dispatched.hidden_states, dispatched.dynamic_scale, counts)
                stream.synchronize()
                cold_ns = time.perf_counter_ns() - gmm_start
            else:
                ready, cold = partition_groups(counts, physical, ready_slots=physical)
                expanded = torch.empty((tokens * 8, 2048), device='npu', dtype=torch.bfloat16)
                ready_output = ready_end = None
                if ready.experts:
                    ready_start = time.perf_counter_ns()
                    ready_stream.wait_event(stream.record_event())
                    ready_device_start = torch.npu.Event(enable_timing=True)
                    ready_end = torch.npu.Event(enable_timing=True)
                    with torch.npu.stream(ready_stream):
                        ready_device_start.record()
                        ready_output = grouped_mlp(method, slots, dispatched, ready, 96, physical)
                        ready_end.record()
                    if kind != 'split_overlap':
                        ready_end.synchronize()
                        ready_ns = time.perf_counter_ns() - ready_start
                if cold.experts:
                    runs = fallback_runs(cold.experts, set(), 256)
                    ready_active_at_copy_start = ready_end is not None and not ready_end.query()
                    copy_start = time.perf_counter_ns()
                    if kind == 'split_sync':
                        moved, calls = store.copy_runs(fallback, runs)
                    else:
                        copied = queue.copy(_jobs(store, fallback, runs, False), consumed=stream.record_event())
                        moved, calls = copied['bytes'], copied['calls']
                    copy_ns = time.perf_counter_ns() - copy_start
                    ready_complete_by_copy_return = ready_end is not None and ready_end.query()
                    gmm_start = time.perf_counter_ns()
                    cold_output = grouped_mlp(method, fallback, dispatched, cold, 256, {})
                    stream.synchronize()
                    cold_ns = time.perf_counter_ns() - gmm_start
                if ready_end is not None:
                    ready_end.synchronize()
                    ready_device_ms = ready_device_start.elapsed_time(ready_end)
                    if kind == 'split_overlap':
                        ready_ns = time.perf_counter_ns() - ready_start
                scatter_start = time.perf_counter_ns()
                if ready_output is not None:
                    scatter(expanded, ready_output, ready.spans)
                if cold.experts:
                    scatter(expanded, cold_output, cold.spans)
                stream.synchronize()
                scatter_ns = time.perf_counter_ns() - scatter_start
            combine_start = time.perf_counter_ns()
            result = dispatcher.token_combine(expanded, dispatched.combine_metadata)
            stream.synchronize()
            end = time.perf_counter_ns()
            return result.cpu(), dict(wall_ns=end - start, copy_ns=copy_ns, ready_mlp_host_scope_ns=ready_ns,
                                      ready_mlp_device_ms=ready_device_ms,
                                      ready_active_at_copy_start=ready_active_at_copy_start,
                                      ready_complete_by_copy_return=ready_complete_by_copy_return,
                                      cold_mlp_ns=cold_ns, scatter_ns=scatter_ns, combine_ns=end - combine_start,
                                      extra_allocator_peak_bytes=torch.npu.max_memory_allocated() - base,
                                      h2d_bytes=moved, copy_calls=calls)

        reference, _ = run('stock')
        assert torch.isfinite(reference).all() and torch.count_nonzero(reference)
        modes = ('sync', 'split_sync', 'split_pinned_serial', 'split_overlap')
        trials = {kind: [] for kind in modes}
        for attempt in range(4):
            for kind in modes if attempt % 2 == 0 else reversed(modes):
                actual, timing = run(kind)
                error = (reference.float() - actual.float()).abs()
                outside = (~torch.isclose(actual, reference, atol=.01, rtol=.01)).sum().item()
                assert not outside, (label, kind, error.max().item(), outside)
                if attempt:
                    trials[kind].append(dict(**timing, max_abs=error.max().item()))
        stats = {kind: dict(samples=samples, max_abs=max(s['max_abs'] for s in samples),
                            medians={key: median(s[key] for s in samples) for key in samples[0]})
                 for kind, samples in trials.items()}
        cases[label] = dict(tokens=tokens, requested_experts=len(ids), measurements=stats)
        print('ready/cold fixture:', label, flush=True)
    return dict(passed=True, cases=cases, pinned_staging_bytes=8 << 20,
                workload='real layer-0 packed parameters and native dispatch/combine, constructed routes',
                timing='host scopes include waits and can overlap; serial versus overlap isolates launch ordering')
