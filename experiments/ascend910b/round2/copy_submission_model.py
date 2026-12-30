"""Recompute byte/call trade-offs from a route trace and physical field layouts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from replay_routes import read_trace


def runs_for(experts, extra_rows=0):
    runs = []
    for expert in sorted(experts):
        if runs and expert - runs[-1][1] <= extra_rows:
            runs[-1] = (runs[-1][0], expert + 1)
        else:
            runs.append((expert, expert + 1))
    return runs


def estimate(rows, layout, *, full_small, matrix_gap=0):
    result = Counter()
    owner = None
    known = set()
    for row in rows:
        if not row['fallback']:
            continue
        assert sum(layout.values()) == row['expert_bytes']
        if owner != row['layer']:
            owner = row['layer']
            known.clear()
        missing = set(row['experts']) - known
        if not missing:
            continue
        for field, size in layout.items():
            if full_small and size <= 4096:
                runs = [] if known else [(0, row['num_experts'])]
            else:
                runs = runs_for(missing, matrix_gap if size > 4096 else 0)
            result['calls'] += len(runs)
            result['bytes'] += size * sum(end - start for start, end in runs)
        # Conservative: count only complete demanded rows as reusable. One
        # matrix might have over-copied a gap while another did not.
        known.update(missing)
    return dict(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('route', type=Path)
    p.add_argument('layout_rpc', type=Path)
    args = p.parse_args()
    layer = json.loads(args.layout_rpc.read_bytes())['results'][0]['layers'][0]
    layout = {field: v['storage_bytes'] // layer['slot_count'] for field, v in layer['fields'].items()}
    rows = read_trace(args.route)
    result = {'rows': len(rows), 'row_bytes': layout,
              'exact': estimate(rows, layout, full_small=False),
              'whole_small_fields': estimate(rows, layout, full_small=True),
              'whole_small_and_one_matrix_gap': estimate(rows, layout, full_small=True, matrix_gap=1)}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
