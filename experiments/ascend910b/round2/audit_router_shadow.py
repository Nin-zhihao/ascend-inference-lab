"""Audit measured router predictions and replay bounded transfer without issuing H2D."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from audit_w4_baseline import read


def replay(rows, bytes_per_ns, max_predictions=4):
    counts = Counter()
    samples = {key: [] for key in ('activation_d2h_ns', 'router_cpu_ns', 'router_wall_ns', 'previous_expert_path_ns')}
    for row in rows:
        assert row['next_layer'] in range(1, 40)
        demand, resident = set(row['demand']), set(row['next_resident'])
        misses = set(row['misses'])
        assert demand == {item for routes in row['route_rows'] for item in routes}
        assert misses == (set() if row['fallback'] else demand - resident)
        if not row['fallback']:
            assert row['actual_h2d_bytes'] == len(misses) * row['expert_bytes']
        assert len(row['predicted']) == len(row['route_rows']) == row['tokens']
        counts['layers'] += 1
        counts['same_input_topk_hits'] += row['control_hits']
        counts['topk_count'] += row['control_routes']
        counts['next_input_topk_hits'] += sum(len(set(p) & set(a)) for p, a in zip(row['predicted'], row['route_rows']))
        counts['actual_h2d_bytes'] += row['actual_h2d_bytes']
        counts['decode_slot_misses'] += len(misses)
        for key, values in samples.items():
            values.append(row[key])
        if row['fallback']:
            counts['fallback_steps'] += 1
            continue
        # Stable frequency order. Ties resolve by logical ID.
        ranked = Counter(expert for token in row['predicted'] for expert in token if expert not in resident)
        predicted = sorted(ranked, key=lambda e: (-ranked[e], e))[:max_predictions]
        transfer_ns = row['expert_bytes'] / bytes_per_ns
        elapsed = row['activation_d2h_ns'] + row['router_wall_ns']
        for expert in predicted:
            elapsed += transfer_ns
            useful = expert in misses
            on_time = elapsed <= row['previous_expert_path_ns']
            counts['predicted_misses'] += 1
            counts['useful_misses'] += useful
            counts['on_time_predictions'] += on_time
            counts['on_time_useful'] += on_time and useful
            # Idealized: stage and submission are free, all ready useful bytes hide pure transfer.
            if on_time and useful:
                counts['avoidable_transfer_ns'] += transfer_ns
    def rate(num, den):
        return counts[num] / counts[den] if counts[den] else 0.0
    return dict(counts=counts, medians_ns={k: median(v) for k, v in samples.items()},
                measured_router_cpu_ns=sum(samples['router_cpu_ns']),
                measured_activation_d2h_ns=sum(samples['activation_d2h_ns']),
                same_input_topk_match=rate('same_input_topk_hits', 'topk_count'),
                next_input_topk_match=rate('next_input_topk_hits', 'topk_count'),
                prediction_precision=rate('useful_misses', 'predicted_misses'),
                estimated_on_time_rate=rate('on_time_predictions', 'predicted_misses'),
                estimated_on_time_miss_coverage=rate('on_time_useful', 'decode_slot_misses'))


def audit(root, w8_root=None):
    w8_root = w8_root or root
    for attempt in {root, w8_root}:
        before, after = [read(attempt / f'production-{state}.json') for state in ('before', 'restored')]
        assert after['passed'] and after['health'] == 200 and after['status'] == before['status']
    results = {}
    # 19.16 GiB/s observed for queued 1-MiB pinned H2D. This assumes
    # that bandwidth even for scale/bias rows and omits packing and stalls.
    bytes_per_ns = 19.16 * 2**30 / 1e9
    for label in ('w4-96', 'w8-128'):
        dst = (w8_root if label.startswith('w8') else root) / label
        assert read(dst / 'status.json')['passed']
        modes = {}
        for n in (4, 8, 16):
            assert read(dst / f'c{n}-armed.json') == {'armed': 40, 'cpu_threads': 1}
            trace = read(dst / f'c{n}-shadow.json')
            traffic = read(dst / f'c{n}-traffic.json')['runtimes'][0]['transfer_breakdown']
            assert trace['rows'] and trace['no_speculative_transfer']
            assert len(trace['rows']) % 39 == 0
            assert [row['next_layer'] for row in trace['rows']] == list(range(1, 40)) * (len(trace['rows']) // 39)
            summary = next(dst.glob(f'c{n}-mixed-domain-cold/summary.json'))
            assert read(summary)['valid'] == n
            assert traffic['speculative_h2d'] == traffic['speculative_d2d'] == 0
            modes[n] = {k: replay(trace['rows'], bytes_per_ns, k) for k in (1, 2, 4)}
        results[label] = modes
    return dict(pinned_reference_gib_s=19.16, results=results, actual_expert_prefetch=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--w8-evidence', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.evidence, args.w8_evidence), indent=2))
