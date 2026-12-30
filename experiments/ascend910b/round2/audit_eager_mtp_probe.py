"""Audit eager MTP worker commit counters, route fingerprints, and client token IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_w4_baseline import read


def tokens(rows):
    seq = {}
    for row in rows:
        choice, = row['response']['choices']
        ids = choice['token_ids']
        assert len(ids) == row['response']['usage']['completion_tokens'] == 32
        seq[row['seq']] = ids
    return seq


def rollback(case, depth):
    outcome = Counter()
    assert case['complete']
    assert all(row['mode'] == 'NONE' and row['event'] == 'dispatch' for row in case['graph']['rows'])
    for step in case['steps']:
        widths = [b - a for a, b in zip(step['width'], step['width'][1:])]
        assert len(widths) == step['n']
        if any(step['prefill']) and not all(step['prefill']):
            outcome['mixed'] += 1
        for i, width in enumerate(widths):
            sampled, rejected = step['sampled'][i], step['rejected'][i]
            assert step['computed_after'][i] == step['computed_before'][i] + width - rejected
            assert step['total_after'][i] == step['total_before'][i] + sampled
            assert step['mamba_accepted'][i] == max(sampled, 1)
            if not step['prefill'][i] and width > 1:
                assert width <= depth + 1 and sampled + rejected == width
                outcome['full' if not rejected else 'rejected' if sampled == 1 else 'partial'] += 1
    for stage in ('verify', 'draft'):
        matching = [route for route in case['routes'] if route['stage'] == stage]
        assert matching and all(len(row['ids']['sha256']) == len(row['weights']['sha256']) == 64 for row in matching)
        outcome[f'{stage}_route_calls'] = len(matching)
    return outcome


def audit(root):
    before, after = (read(root / f'production-{when}.json') for when in ('before', 'restored'))
    assert after['passed'] and before['status'] == after['status']
    paths = [root / mode for mode in ('stock', 'offload')]
    stats = [read(p / 'status.json') if (p / 'status.json').exists() else dict(completed=False) for p in paths]
    if not all(s['completed'] for s in stats):
        return dict(status='FAIL', stage_status=stats)
    depth = json.loads(read(paths[0] / 'launch.json')['command'][-1])['num_speculative_tokens']
    counts, cases = [Counter(), Counter()], {}
    for label in ('paired', 'mixed'):
        observations = [read(p / f'{label}-observed.json') for p in paths]
        for stats, observed in zip(counts, observations, strict=True):
            stats.update(rollback(observed, depth))
        client_ids = [tokens(read(p / f'{label}-requests.json')) for p in paths]
        case = dict(client_ids_equal=client_ids[0] == client_ids[1])
        if label == 'paired':
            case['worker_commits_equal'] = observations[0]['steps'] == observations[1]['steps']
            case['routes_equal'] = observations[0]['routes'] == observations[1]['routes']
        cases[label] = case
    configs = [read(p / 'paired-config.json') for p in paths]
    kv_equal = configs[0]['kv'] == configs[1]['kv']
    covered = all(stats[c] for stats in counts for c in ('full', 'rejected', 'mixed'))
    if depth == 2:
        covered = covered and all(stats['partial'] for stats in counts)
    return dict(status='DIAGNOSTIC_PASS' if covered and kv_equal and all(all(c.values()) for c in cases.values()) else 'FAIL',
                depth=depth, outcomes=counts, cases=cases, fixed_kv_layout_equal=kv_equal,
                physical_kv_state_comparison=False, graph_mtp=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    print(json.dumps(audit(parser.parse_args().evidence), indent=2))
