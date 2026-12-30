"""Compare W4 96-slot board smoke against its same-window W4 stock control."""
import argparse
import json
from pathlib import Path

from audit_w4_baseline import cell, public_launch, read


def audit(root):
    stock, candidate = (root / name for name in ('stock', 'offload'))
    original, changed = (read(p / 'launch.json') for p in (stock, candidate))
    assert not original['offload'] and changed['offload']
    assert original['image'] == changed['image'] and original['mount'] == changed['mount']
    assert changed['sha256'] == read(root / 'candidate-overlay.json')
    cmd = changed['command']
    pos = cmd.index('--additional-config') + 1
    additional = json.loads(cmd[pos])
    assert additional.pop('routed_expert_offload') == dict(enabled=True, expert_scheme='W4A8_DYNAMIC', slots=96,
                                                           policy='cache', fallback_mode='demand')
    assert additional == json.loads(original['command'][pos])
    cmd[pos] = original['command'][pos]
    assert public_launch(original) == public_launch(changed)

    native = read(root / 'native.json')['candidate_store']
    stock_stats = read(stock / 'actual-weights-kv.json')
    candidate_stats = read(candidate / 'actual-weights-kv.json')
    assert stock_stats['kv'] == candidate_stats['kv']
    observed = read(candidate / 'candidate-traffic.json')
    assert len(observed['layers']) == 40 and len(observed['runtimes']) == 1
    for layer in observed['layers']:
        assert layer['slot_count'] == 96 and layer['loaded_experts'] == 256
        assert layer['source_experts'] == 256 and len(layer['fields']) == 6
        assert all(f['storage_bytes'] == 96 * native['field_sizes'][name] for name, f in layer['fields'].items())
    runtime = observed['runtimes'][0]
    counters = runtime['stats']
    assert runtime['fallback_bytes'] == 256 * native['bytes_per_expert']
    assert runtime['transfer_breakdown']['demand_h2d'] == counters['h2d_bytes']
    assert all(v == 0 for k, v in runtime['transfer_breakdown'].items() if k != 'demand_h2d')
    assert counters['slot_h2d_bytes'] == counters['misses'] * native['bytes_per_expert']
    assert counters['fallback_h2d_bytes'] == counters['fallback_rows_loaded'] * native['bytes_per_expert']
    assert counters['h2d_bytes'] == counters['fallback_h2d_bytes'] + counters['slot_h2d_bytes']

    teacher = read(next(candidate.glob('*-teacher.json')))
    assert len(teacher['comparisons']) == 8 and len(teacher['layers']) == 320
    assert all(row['allclose'] and row['finite'] for row in teacher['layers'] + teacher['comparisons'])
    assert all(row['top1_equal'] for row in teacher['comparisons'])
    cells = []
    for n in (1, 8):
        for domain in ('same-domain', 'mixed-domain'):
            dirs = [p / f'c{n}-{domain}' for p in (stock, candidate)]
            manifests = [read(path / 'manifest.json') for path in dirs]
            assert all(manifests[0][key] == manifests[1][key] for key in ('input_sha256', 'script_sha256'))
            lhs, rhs = [cell((path / 'requests.jsonl').read_bytes(), n) for path in dirs]
            cells.append(dict(concurrency=n, domain=domain, baseline=lhs, offload=rhs))
    assert read(root / 'production-restored.json')['passed']
    return dict(probe=native, traffic=counters, storage_equal=True, cells=cells,
                before_workload_npu_allocated={'stock': stock_stats['allocated'], 'offload': candidate_stats['offload']['allocated']},
                teacher_max_abs=max(x['max_abs'] for x in teacher['comparisons']),
                layer_max_abs=max(x['max_abs'] for x in teacher['layers']), formal_g1=False, formal_g2=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    print(json.dumps(audit(p.parse_args().evidence), indent=2))
