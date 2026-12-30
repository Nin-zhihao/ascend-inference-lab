"""Project W4 readiness allocation for slot screening from the on-board C96 pair."""
import argparse
import json
from pathlib import Path


def project(audit):
    probe = audit['probe']
    snapshot = audit['before_workload_npu_allocated']
    layers = 40
    reference = probe['physical_slots']
    experts = probe['logical_experts']
    stride = probe['bytes_per_expert']
    return [
        dict(slots=slots, slot_weight_bytes=layers * slots * stride, full_index_pool_bytes=experts * stride,
             projected_allocator_saving_bytes=snapshot['stock'] - snapshot['offload'] + (reference - slots) * layers * stride)
        for slots in (64, 96, 112, 128, 192)
    ]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit', type=Path)
    args = p.parse_args()
    print(json.dumps(dict(formal_g2=False, assumption='all non-slot allocator bytes remain unchanged',
                          candidates=project(json.loads(args.audit.read_bytes()))), indent=2))
