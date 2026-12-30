"""Independently recompute C8 timings/traffic and route replay from raw evidence."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from replay_routes import POLICIES, read_trace, replay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import summarize  # noqa: E402


def read(path):
    return json.loads(path.read_bytes())


def text(row):
    return ''.join(choice.get('text', '') for event in row['events'] for choice in event['data'].get('choices', []))


def cell(root, label):
    manifest = read(root / label / 'manifest.json')
    args = manifest['arguments']
    assert (args['concurrency'], args['requests'], args['output_tokens']) == (8, 8, 32)
    raw = read_trace(root / label / 'requests.jsonl')
    assert sorted(row['sequence'] for row in raw) == list(range(8))
    summary = summarize(raw, 1024, 32)
    assert summary['passed'] and summary == read(root / label / 'summary.json')
    return manifest, raw, summary


def audit(root, demand, full, *, coalesced=False):
    control = 'demand' if coalesced else 'full'
    candidate = 'demand_small_coalesced' if coalesced else 'demand'
    phases = ((control, full), (candidate, demand))
    sources = {mode: read(root / f'{phase}-launch.json') for mode, phase in phases}
    assert sources[candidate]['file_sha256'] == sources[control]['file_sha256']
    for mode, launch in sources.items():
        assert '--enforce-eager' in launch['command'] and '--profiler-config' not in launch['command']
        config = json.loads(launch['command'][launch['command'].index('--additional-config') + 1])
        assert config['routed_expert_offload'].pop('fallback_mode') == mode
        launch['command'][launch['command'].index('--additional-config') + 1] = config
    assert sources[candidate]['command'] == sources[control]['command'] and sources[candidate]['env'] == sources[control]['env']
    cells = []
    for domain in ('same-domain', 'mixed-domain'):
        for temperature in ('cold', 'hot'):
            output = dict(domain=domain, temperature=temperature)
            texts, manifests = {}, {}
            for mode, phase in phases:
                label = f'{phase}-{domain}-{temperature}-diagnostic'
                manifest, raw, summary = cell(root, label)
                texts[mode] = {r['sequence']: text(r) for r in raw}
                manifests[mode] = (manifest['input_sha256'], manifest['script_sha256'])
                before, after = (read(root / f'{label}-{suffix}.json')['results'][0]['runtimes'][0]
                                 for suffix in ('before', 'stats'))
                assert not before.get('prefetch') and not after.get('prefetch')
                stats = {name: value - before['stats'].get(name, 0) for name, value in after['stats'].items()}
                assert stats['slot_h2d_bytes'] + stats['fallback_h2d_bytes'] == stats['h2d_bytes']
                assert stats['hits'] + stats['misses'] == stats['expert_demand']
                if coalesced:
                    transfers = {name: value - before['transfer_breakdown'][name]
                                 for name, value in after['transfer_breakdown'].items()}
                    assert transfers.pop('demand_h2d') == stats['h2d_bytes']
                    assert not any(transfers.values())
                output[mode] = dict(summary=summary, traffic=stats)
            assert manifests[candidate] == manifests[control]
            output['same_generated_text'] = sum(texts[candidate][i] == texts[control][i] for i in range(8))
            cells.append(output)
    return cells


def audit_routes(root, phase):
    output = {}
    for concurrency in (1, 4, 8, 16):
        previous_cold = {}
        for cache in ('cold', 'hot'):
            sets = {}
            for domain in ('same-domain', 'mixed-domain'):
                label = f'{phase}-route-c{concurrency}-{domain}-{cache}'
                sets[domain] = rows = read_trace(root / f'{label}-routes.jsonl')
                if not rows or len(rows) % 40:
                    raise ValueError(f'incomplete 40-layer trace: {label}')
                counts = defaultdict(Counter)
                assert read(root / label / 'summary.json')['valid'] == concurrency
                for position, row in enumerate(rows):
                    experts = row['experts']
                    repeats = row['multiplicities']
                    assert row['layer'] == position % 40 and row['num_experts'] == 256
                    assert len(repeats) == len(experts) and experts == sorted(set(experts))
                    assert all(n >= 1 for n in repeats)
                    counts[row['phase']].update(rows=1, expert_uses=sum(repeats), unique_demand=len(experts),
                                                fallback_steps=int(row['fallback']))
                output[label] = dict(phases=dict(counts), demand_128=replay(rows, 128, 'lru',
                                                                           prefix=previous_cold.get(domain, ())))
            if cache == 'cold':
                previous_cold = sets
                # A distinct domain trains the frozen hot set. Each cold trace
                # starts with empty cache, exactly as the online cold run does.
                rows, train = sets['mixed-domain'], sets['same-domain']
                label = f'{phase}-route-c{concurrency}-mixed-domain-{cache}'
                output[label]['replay'] = {str(n): {p: replay(rows, n, p, training=train) for p in POLICIES}
                                           for n in (64, 128, 192)}
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--demand', default='e3-candidate-215')
    parser.add_argument('--full', default='e3-candidate-216')
    parser.add_argument('--coalesced', action='store_true')
    args = parser.parse_args()
    if args.coalesced:
        result = dict(c8=audit(args.evidence, 'e3-candidate-217', 'e3-candidate-218', coalesced=True))
    else:
        result = dict(c8=audit(args.evidence, args.demand, args.full), routes=audit_routes(args.evidence, args.demand))
    print(json.dumps(result, indent=2))
