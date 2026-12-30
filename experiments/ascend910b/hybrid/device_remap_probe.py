"""OpenSpec 2.5: compare routing boundaries on the pinned SGLang NPU image."""
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu
from torch.profiler import record_function

from freeze_inputs import CASES, SPLITS, make_case
from slots import ExpertCapacityError, SynchronousExpertSlots

EXPERTS, SLOTS = 256, 112
CASES_TO_RUN = ('hit', 'cold_repeat', 'decode8', 'boundary14', 'overflow15')


def device_plan(ids, owners, age, experts, slot_ids, positions):
    """Fixed-size, read-only plan. The consumer must check overflow before publishing."""
    matches = experts[:, None] == ids[None, :]
    first = torch.where(matches, positions[None, :], ids.numel()).min(dim=1).values
    required = first < ids.numel()
    resident = experts[:, None] == owners[None, :]
    present = resident.any(dim=1)
    expert_slots = torch.where(resident, slot_ids[None, :], SLOTS).min(dim=1).values
    requested_owners = required.index_select(0, owners.clamp_min(0)) & (owners >= 0)
    # Unique keys preserve the synchronous policy's first-use and slot tie order.
    protected_age = age.max() + 2
    target_age = torch.where(requested_owners, protected_age, torch.where(owners < 0, -1, age))
    free_slots = (target_age * SLOTS + slot_ids).argsort()
    miss = required & ~present
    miss_order = torch.where(miss, first, ids.numel()) * EXPERTS + experts
    sorted_experts = miss_order.argsort()
    miss_count = miss.to(torch.int32).sum(dtype=torch.int64)
    overflow = required.to(torch.int32).sum(dtype=torch.int64) > SLOTS
    ranks = sorted_experts.argsort().index_select(0, ids)
    next_slots = free_slots.index_select(0, ranks.clamp_max(SLOTS - 1))
    mapped = torch.where(present.index_select(0, ids), expert_slots.index_select(0, ids), next_slots)
    mapped = torch.where(overflow, -1, mapped)
    updates = sorted_experts[:SLOTS]
    update_mask = (slot_ids < miss_count) & ~overflow
    return mapped, torch.where(update_mask, updates, -1), torch.where(update_mask, free_slots, -1), miss_count, overflow


def run_case(name, fixture, output):
    ids_cpu = fixture['ids'].reshape(-1)
    weights_cpu = fixture['weights'].reshape(-1)
    owners_cpu = fixture['slot_owner'].tolist()
    ids = torch.tensor(ids_cpu, device='npu', dtype=torch.int64)
    weights = torch.tensor(weights_cpu, device='npu')
    owners = torch.tensor(owners_cpu, device='npu', dtype=torch.int64)
    age = torch.arange(SLOTS, device='npu', dtype=torch.int64) % 7 + 1
    slots = torch.arange(SLOTS, device='npu', dtype=torch.int64)
    experts = torch.arange(EXPERTS, device='npu', dtype=torch.int64)
    positions = torch.arange(ids.numel(), device='npu', dtype=torch.int64)
    gold = SynchronousExpertSlots(SLOTS, EXPERTS)
    gold.owners[:] = owners_cpu
    gold.recency[:] = [slot % 7 + 1 for slot in range(SLOTS)]
    gold.step = 8

    def host_map():
        start = time.perf_counter_ns()
        routes = ids.cpu().tolist()
        read_ns = time.perf_counter_ns() - start
        state = SynchronousExpertSlots(SLOTS, EXPERTS)
        state.owners[:] = owners_cpu
        state.recency[:] = gold.recency
        changes = []
        try:
            mapping, count = state.stage(routes, lambda expert, slot: changes.append((expert, slot)))
            mapped = [mapping[expert] for expert in routes]
            overflow = False
        except ExpertCapacityError:
            count = len(set(routes) - set(owners_cpu))
            mapped = [-1] * len(routes)
            overflow = True
        plan_ns = time.perf_counter_ns() - start - read_ns
        return (torch.tensor(mapped, dtype=torch.int64).npu(), changes, count, overflow), (read_ns, plan_ns)

    def on_device():
        return device_plan(ids, owners, age, experts, slots, positions)

    def baseline():
        return ids, weights

    torch.npu.synchronize()
    (host_ids, changes, count, overflow), _ = host_map()
    remap, updates, targets, misses, device_overflow = on_device()
    observed = [(a, b) for a, b in zip(updates.cpu().tolist(), targets.cpu().tolist()) if a >= 0]
    assert observed == changes, (name, observed, changes)
    assert misses.item() == count and device_overflow.item() == overflow
    assert torch.equal(remap.cpu(), host_ids.cpu()), name
    assert torch.equal(weights.cpu(), torch.from_numpy(weights_cpu)), name
    if not overflow:
        next_owners = owners_cpu.copy()
        for expert, slot in observed:
            next_owners[slot] = expert
        assert [next_owners[slot] for slot in remap.cpu().tolist()] == ids_cpu.tolist(), name
    timings = []
    operations = {'B0': baseline, 'sync_p': host_map, 'device': on_device}
    for repeat in range(15):
        order = list(operations)
        order = order[repeat % 3:] + order[:repeat % 3]
        for label in order:
            torch.npu.synchronize()
            started = time.perf_counter_ns()
            result = operations[label]()
            issued = time.perf_counter_ns()
            torch.npu.synchronize()
            ended = time.perf_counter_ns()
            entry = dict(arm=label, repeat=repeat, warmup=repeat < 3, start_ns=started,
                         submit_ns=issued-started, wait_ns=ended-issued, wall_ns=ended-started)
            if label == 'sync_p':
                entry['readback_ns'], entry['host_plan_ns'] = result[1]
            timings.append(entry)
    if name in ('hit', 'decode8'):
        with torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,
                                                    torch_npu.profiler.ProfilerActivity.NPU]) as prof:
            for label, operation in operations.items():
                with record_function('route/' + label):
                    operation()
                    torch.npu.synchronize()
        prof.export_chrome_trace(str(output / f'{name}.json'))
    return dict(case=name, rows=fixture['ids'].shape[0], unique=len(set(ids_cpu.tolist())),
                unique_miss=count, overflow=overflow, updates=observed, slot_owner=owners_cpu,
                logical_ids=fixture['ids'].tolist(), physical_ids=remap.cpu().view_as(torch.from_numpy(fixture['ids'])).tolist(),
                weights_sha256=hashlib.sha256(weights_cpu.tobytes()).hexdigest(), wall_median_ns={
                    arm: statistics.median(x['wall_ns'] for x in timings if x['arm'] == arm and not x['warmup'])
                    for arm in operations}, timeline=timings)


def main():
    import sys
    output = Path(sys.argv[1])
    torch.npu.set_device(0)
    assert '910B' in torch.npu.get_device_name(0)
    torch.set_num_threads(1)
    frozen = json.loads(Path('/probe/single-layer-freeze.json').read_text())['cases']
    for name in CASES_TO_RUN:
        i, rows = next((i, rows) for i, (case, rows) in enumerate(CASES) if case == name)
        fixture = make_case(name, rows, SPLITS['screen'], i)
        for field, data in fixture.items():
            assert hashlib.sha256(data.tobytes()).hexdigest() == frozen[f'screen/{name}'][field]['sha256'], field
        print(json.dumps(run_case(name, fixture, output)), flush=True)


if __name__ == '__main__':
    main()
