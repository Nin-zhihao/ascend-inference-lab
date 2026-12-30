"""Audit same-prefix ordered routing, dispatch mode and failure atomicity."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from audit_w4_candidate import audit as audit_candidate


def read(path):
    return json.loads(path.read_bytes())


def audit(root):
    result = audit_candidate(root)
    paths = Counter()
    stock, offload = [read(root / side / 'ordered-routes.json')['rows'] for side in ('stock', 'offload')]
    assert len(stock) == len(offload) == 40 * 8
    layers = set()
    for left, right in zip(stock, offload):
        assert left['path'] == 'stock'
        assert all(left[k] == right[k] for k in ('layer', 'logical_ids', 'weights'))
        layers.add(left['layer'])
        paths[right['path']] += 1
    assert len(layers) == 40 and set(paths) == {'fallback', 'slot'}
    failures = result['probe']['failures']
    assert set(failures) == {'slot_eviction', 'fallback'}
    for state in failures.values():
        assert state['real_h2d_before_injection'] > 0 and state['owner_unpublished']
        assert state['retry_all_fields_byte_exact'] and state['repeated_route']
    result.update(route_calls=len(stock), route_layers=len(layers), candidate_dispatch_paths=dict(paths))
    data = read(root / 'offload' / 'host-timing.json')
    scoped = {key: dict(calls=len(values), total_ms=sum(values) / 1e6, median_ms=statistics.median(values) / 1e6)
              for key, values in data['samples_ns'].items() if values}
    assert scoped['fallback_h2d']['calls'] and scoped['native_moe']['calls'] and scoped['compute_boundary_wait']['calls']
    result['timing'] = dict(type=data['timing'], scoped=scoped,
                            profiled_workload=read(root / 'offload/c8-mixed-domain-host-timing/summary.json'))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    print(json.dumps(audit(p.parse_args().evidence), indent=2))
