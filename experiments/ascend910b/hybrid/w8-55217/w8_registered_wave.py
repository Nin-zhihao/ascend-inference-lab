"""Copy consecutive active physical rows from the pre-registered W8 banks."""
from sglang.kernels.ops.moe import paged_experts_npu as paging


def runs(experts):
    start = end = experts[0]
    for expert in experts[1:]:
        if expert <= end:
            raise ValueError('expert IDs must be strictly increasing')
        if expert != end + 1:
            yield start, end + 1
            start = expert
        end = expert
    yield start, end + 1


def copy_wave(banks, slots, experts, lo, capacity):
    if len(banks) != 6 or len(slots) != 6 or not experts:
        raise ValueError('incomplete W8 wave')
    spans = list(runs(experts))
    if experts[0] < lo or experts[-1] >= lo + capacity or any(not bank.registered for bank in banks):
        raise ValueError('unregistered source or invalid W8 wave')
    # The registered source stays immutable for the worker lifetime. All copies,
    # the subsequent GMM and next wave use the same NPU stream.
    for bank, slot in zip(banks, slots, strict=True):
        for start, stop in spans:
            paging.npu_copy_storage_h2d(slot, bank.tensor[start:stop], num_rows=stop-start,
                                        slot_offset=start-lo, non_blocking=True)
    return 6 * len(spans)
