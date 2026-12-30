"""Recompute candidate screening throughput and transfer deltas from requests and counters."""
import argparse
import json
from pathlib import Path
import re

from audit_w4_baseline import cell, read


HBM = re.compile(r'\b(\d+)\s*/\s*(65536)\s*\|')


def audit(root):
    before, after = (read(root / f'production-{label}.json') for label in ('before', 'restored'))
    assert after['passed'] and before['status'] == after['status']
    runs = {}
    protocol = {}
    for path in sorted(p for p in root.iterdir() if p.is_dir()):
        launch = read(path / 'launch.json')
        status = read(path / 'status.json')
        if not status['passed']:
            runs[path.name] = status
            continue
        fields = HBM.findall((path / 'hbm-ready.txt').read_text(encoding='utf-8', errors='replace'))
        assert len(fields) == 1
        allocated = read(path / 'allocation.json')
        result = dict(passed=True, slots=launch['slots'], hbm_after_ready_mib=int(fields[0][0]), cells={})
        if launch['slots']:
            allocation = allocated['runtimes'][0]
            result.update(allocated_bytes=allocated['allocated'], fallback_bytes=allocation['fallback_bytes'],
                          host_bytes=allocation['host_bytes'], pinned_bytes=allocation['pinned_bytes'])
            assert len(allocated['layers']) == 40
            row_bytes, remainder = divmod(allocation['fallback_bytes'], 256)
            assert not remainder
            assert all(layer['slot_count'] == launch['slots'] and layer['loaded_experts'] == 256
                       and sum(f['storage_bytes'] for f in layer['fields'].values()) == launch['slots'] * row_bytes
                       for layer in allocated['layers'])
            previous = read(path / 'post-warmup-traffic.json')['runtimes'][0]['stats']
        for n in (4, 8, 16):
            for temperature in ('cold', 'hot'):
                observed = path / f'c{n}-mixed-domain-{temperature}'
                manifest = read(observed / 'manifest.json')
                fingerprints = tuple(manifest[k] for k in ('input_sha256','script_sha256'))
                assert protocol.setdefault(n, fingerprints) == fingerprints
                record = cell((observed / 'requests.jsonl').read_bytes(), n)
                if launch['slots']:
                    data = read(path / f'c{n}-{temperature}-traffic.json')['runtimes'][0]
                    assert not any(v for k,v in data['transfer_breakdown'].items() if k != 'demand_h2d')
                    latest = data['stats']
                    delta = {key: value - previous[key] for key, value in latest.items()}
                    assert min(delta.values()) >= 0
                    assert delta['hits'] + delta['misses'] == delta['expert_demand']
                    assert delta['slot_h2d_bytes'] == row_bytes * delta['misses']
                    assert delta['fallback_h2d_bytes'] == row_bytes * delta['fallback_rows_loaded']
                    assert delta['h2d_bytes'] == delta['slot_h2d_bytes'] + delta['fallback_h2d_bytes']
                    record['traffic'] = delta
                    previous = latest
                result['cells'][f'c{n}-{temperature}'] = record
        runs[path.name] = result
    return dict(fixed_kv_screen=True, formal_gate=False, results=runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    print(json.dumps(audit(parser.parse_args().evidence), indent=2))
