"""Require real PIECEWISE replays, changing resident routes and paired output."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from audit_w4_baseline import read


def outputs(path, request_count):
    result = {}
    for line in (path / 'requests.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        assert row['sse_done'] and row['http_status'] == 200 and row['error'] is None
        assert row['usage']['prompt_tokens'] == 1024 and row['usage']['completion_tokens'] == 8
        assert row['sequence'] not in result
        result[row['sequence']] = ''.join(choice.get('text', '') for event in row['events']
                                         for choice in event['data'].get('choices', ()))
    assert sorted(result) == list(range(request_count))
    return result


def audit(root):
    before, after = (read(root / f'production-{state}.json') for state in ('before', 'restored'))
    assert after['passed'] and before['status'] == after['status']
    stock_root = root
    reference = root / 'stock-reference.json'
    if reference.is_file():
        name = read(reference)['source']
        assert name.startswith('piecewise-') and name[10:].isdigit()
        stock_root = root.parent / name
        assert read(stock_root / 'checkpoint.json') == read(root / 'checkpoint.json')
        assert read(stock_root / 'eager-screen-config.json') == read(root / 'eager-screen-config.json')
        assert read(stock_root / 'production-restored.json')['passed']
    paths = dict(stock=stock_root / 'stock', offload=root / 'offload')
    eager_root = stock_root / 'stock-eager'
    statuses = {name: read(p / 'status.json') if (p / 'status.json').exists() else {'completed': False}
                for name, p in (paths | {'stock-eager': eager_root}).items()}
    if not all(x['completed'] for x in statuses.values()):
        return dict(status='FAIL', statuses=statuses)
    route_fields = ('layer', 'route_id_hash', 'route_weight_hash')
    eager = read(eager_root / 'c1-ordered-routes.json')
    assert len(eager) == 40 * 8 and set(r['layer'] for r in eager) == set(range(40))
    cells = []
    for n in (1, 4, 8, 16):
        dirs = (paths['stock'], paths['offload'])
        logs = [read(p / f'c{n}-observed.json') for p in dirs]
        shapes = []
        for run in logs:
            observed = Counter()
            for row in run['graph']['rows']:
                assert row['stage'] == 'target' and row['event'] == 'dispatch'
                assert row['mode'] in ('NONE','PIECEWISE')
                mode = row['mode']
                if mode == 'PIECEWISE':
                    mode += '/exact' if row['actual_tokens'] == row['capture_tokens'] else '/padded'
                observed[mode] += row['count']
            shapes.append(dict(observed))
        raw = logs[1]['routes']
        active = [r for r in raw if r['replay']]
        layers = {row['layer'] for row in active}
        first = [r for r in active if r['layer'] == 0]
        stock_text, candidate_text = (outputs(d / f'c{n}-mixed-domain-change-routing', n) for d in dirs)
        differences = []
        for sequence, a in stock_text.items():
            b = candidate_text[sequence]
            if a != b:
                first = next((i for i, (left, right) in enumerate(zip(a, b)) if left != right), min(len(a), len(b)))
                differences.append(dict(sequence=sequence, first_different_character=first,
                                        stock_output_sha256=hashlib.sha256(a.encode()).hexdigest(),
                                        offload_output_sha256=hashlib.sha256(b.encode()).hexdigest()))
        same = not differences
        ordered_routes_match = None
        if n == 1:
            ordered = lambda rows: [[row[key] for key in route_fields] for row in rows]
            ordered_routes_match = ordered(raw) == ordered(eager)
            same &= outputs(eager_root / 'c1-mixed-domain-change-routing', n) == outputs(dirs[0] / f'c{n}-mixed-domain-change-routing', n)
        traffic = Counter()
        expert_sizes = set()
        for record in raw:
            delta = record['stats']
            assert delta['slot_forwards'] + delta['fallback_forwards'] == 1
            for count, moved in (('misses','slot_h2d_bytes'), ('fallback_rows_loaded','fallback_h2d_bytes')):
                if delta[count]:
                    assert delta[moved] > 0 and delta[moved] % delta[count] == 0
                    expert_sizes.add(delta[moved] // delta[count])
                else:
                    assert delta[moved] == 0
            traffic.update(delta)
        assert len(expert_sizes) == 1
        passed = (same and all(x['replay'].get('replays', 0) > 0 for x in logs)
                  and ordered_routes_match is not False and len(layers) == 40 and len({str(row['ids']) for row in first}) > 1
                  and traffic['slot_forwards'] > 0 and traffic['fallback_forwards'] > 0)
        cells.append(dict(concurrency=n, traffic=traffic, dispatch=shapes, passed=passed, outputs_match=same,
                          replays=[x['replay'] for x in logs], active_replay_layers=len(layers),
                          ordered_routes_match=ordered_routes_match, expert_bytes=next(iter(expert_sizes)),
                          different_outputs=differences, descriptors=[x['replay_descriptors'] for x in logs]))
    return dict(status='PASS' if all(x['passed'] for x in cells) else 'FAIL', cells=cells,
                formal_g1=False, full_replay=False, mtp=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    print(json.dumps(audit(parser.parse_args().evidence), indent=2))
