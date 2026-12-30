"""Diagnostic D2D fallback variant for the frozen 112-slot W4A8 runtime."""

from contextlib import ExitStack
from unittest.mock import patch


def plan_runs(runs, owners):
    slots = {expert: slot for slot, expert in enumerate(owners) if expert is not None}
    cold, resident = [], []
    for start, end in runs:
        for expert in range(start, end):
            slot = slots.get(expert)
            if slot is None:
                if cold and cold[-1][1] == expert:
                    cold[-1] = (cold[-1][0], expert + 1)
                else:
                    cold.append((expert, expert + 1))
            elif resident and (
                resident[-1][0] + resident[-1][2],
                resident[-1][1] + resident[-1][2],
            ) == (expert, slot):
                target, source, count = resident[-1]
                resident[-1] = (target, source, count + 1)
            else:
                resident.append((expert, slot, 1))
    return cold, resident


def install(runtime, stats, verify=False):
    import torch
    from vllm_ascend.expert_offload import storage

    def wrap(res):
        original = res.store.copy_runs
        verified = set()

        def transfer(dst, runs, *, small_fields):
            assert small_fields == "selected" and dst is runtime.fallback
            cold, resident = plan_runs(runs, res.slots.owners)
            moved, calls = original(dst, cold, small_fields=small_fields)
            # original has fenced the consumer stream, including when cold is empty.
            for name, layout in res.store.layouts.items():
                src = getattr(res.owner, name)
                assert storage.tensor_layout(src, len(res.slots.owners)) == layout
                target = getattr(dst, name).data_ptr()
                for expert, slot, count in resident:
                    size = count * layout.row_bytes
                    address = target + expert * layout.row_bytes
                    storage.acl_copy(
                        address, src.data_ptr() + slot * layout.row_bytes, size, 3
                    )
                    stats["d2d_bytes"] += size
                    stats["d2d_calls"] += 1
                    if verify and name not in verified:
                        actual = torch.empty(size, dtype=torch.uint8, pin_memory=True)
                        storage.acl_copy(actual.data_ptr(), address, size, 2)
                        assert torch.equal(
                            actual,
                            res.store.buffers[name][expert : expert + count].flatten(),
                        )
                        verified.add(name)
                        stats["verified_fields"] += 1
            return moved, calls

        return transfer

    with ExitStack() as hooks:
        for res in runtime.layers:
            hooks.enter_context(patch.object(res.store, "copy_runs", wrap(res)))
        return hooks.pop_all()
