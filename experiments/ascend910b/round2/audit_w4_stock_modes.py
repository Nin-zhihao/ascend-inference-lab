"""Check stock W4 short-mode evidence without treating launch flags as replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from audit_w4_baseline import cell, read
from graph_launch import launch_plan


METRIC = re.compile(r'^vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens)(?:_total)?\{[^}]*\}\s+([\d.eE+-]+)$')
GRAPH_MEMORY = re.compile(r'Graph capturing finished .*? took ([\d.]+) GiB')
MODES = {f'{execution}-{draft}' for execution in ('graph', 'eager')
         for draft in ('no-mtp', 'mtp1', 'mtp2')}


def metrics(path):
    out = Counter()
    for line in path.read_text(encoding='utf-8').splitlines():
        m = METRIC.match(line)
        if m:
            out[m[1]] += float(m[2])
    return out


def audit(root):
    restored = read(root / 'production-restored.json')
    before = read(root / 'production-before.json')
    assert restored['passed'] and restored['status']['id'] == before['status']['id']
    assert restored['status']['model_sha256'] == before['status']['model_sha256']
    reported = {}
    protocol = {}
    assert {p.name for p in root.iterdir() if p.is_dir()} == MODES
    for mode in (root / name for name in sorted(MODES)):
        status = read(mode / 'status.json')
        launch = read(mode / 'launch.json')
        assert launch['offload'] is False and launch['mode'] == mode.name
        assert protocol.setdefault('image', launch['image']) == launch['image']
        assert protocol.setdefault('env', launch['env']) == launch['env']
        assert launch['command'][2] == ('/models/35b' if launch.get('quant') == 'w8' else '/models/35b-w4')
        depth = 0 if mode.name.endswith('no-mtp') else int(mode.name[-1])
        graph = mode.name.startswith('graph-')
        plan = launch_plan(16, depth, 4096, 'FULL_DECODE_ONLY' if graph else 'NONE',
                           cover_draft_decode=bool(depth and graph))
        assert plan == launch['graph']
        tail = len(plan['argv']) + 2
        assert launch['command'][-tail:] == plan['argv'] + ['--worker-extension-cls', 'graph_observer.GraphObserver']
        assert protocol.setdefault('base_command', launch['command'][:-tail]) == launch['command'][:-tail]
        if status['status'] != 'COMPLETED':
            reported[mode.name] = status
            continue
        cells = []
        observed_exact = Counter()
        observed_replay = Counter()
        for n in (4, 8, 16):
            label = f'c{n}'
            base = mode / label
            manifest = read(base / 'manifest.json')
            cell_identity = tuple(manifest[key] for key in ('input_sha256', 'script_sha256'))
            assert protocol.setdefault(n, cell_identity) == cell_identity
            workload = cell((base / 'requests.jsonl').read_bytes(), n)
            initial = metrics(mode / (label + '-metrics-before.txt'))
            after = metrics(mode / (label + '-metrics-after.txt'))
            m = {key: int(after[key] - initial[key]) for key in ('num_drafts', 'num_draft_tokens', 'num_accepted_tokens')}
            assert min(m.values()) >= 0
            assert m['num_accepted_tokens'] <= m['num_draft_tokens']
            graphs = read(mode / (label + '-dispatch.json'))['rows']
            dispatch_paths = Counter()
            replays = Counter()
            matching_target_replays = 0
            matching_exact_dispatch = 0
            for row in graphs:
                if row['event'] == 'dispatch':
                    if row['mode'] == 'FULL':
                        exact = (row['actual_tokens'], row['actual_requests']) == (row['capture_tokens'], row['capture_requests'])
                        shape = 'exact' if exact else 'padded'
                        if shape == 'exact' and row['stage'] == 'target':
                            requests = row['actual_requests']
                            if (row['actual_uniform'] == depth + 1
                                    and row['actual_tokens'] == requests * (depth + 1)):
                                observed_exact[requests] += row['count']
                                if requests == n:
                                    matching_exact_dispatch += row['count']
                    else:
                        shape = row['mode']
                    dispatch_paths[row['stage'] + '/' + shape] += row['count']
                else:
                    assert row['event'] == 'replay' and row['mode'] == 'FULL'
                    replays[row['stage']] += row['count']
                    requests = row['capture_requests']
                    if (row['stage'] == 'target' and requests is not None
                            and row['capture_tokens'] == requests * (depth + 1)
                            and row['capture_uniform'] == depth + 1):
                        observed_replay[requests] += row['count']
                        if requests == n:
                            matching_target_replays += row['count']
            captures = read(mode / (label + '-captures.json'))
            configured_target = ['FULL', n, n * (depth + 1), depth + 1]
            target = captures['managers']['target']
            cells.append(dict(concurrency=n, workload=workload, counters=m, graphs=dispatch_paths,
                              full_replays=replays, target_captured=configured_target in target['captured'],
                              target_matching_full_replays=matching_target_replays,
                              target_matching_exact_dispatch=matching_exact_dispatch, capture=captures))
        statuses = []
        for c in cells:
            effective = c['counters']['num_accepted_tokens'] > 0 if depth else c['counters']['num_draft_tokens'] == 0
            if graph:
                effective &= (c['target_captured'] and c['target_matching_full_replays'] > 0
                              and c['target_matching_exact_dispatch'] > 0)
            else:
                effective &= not c['full_replays'] and not c['capture']['managers']['target']['captured']
            statuses.append(effective)
        capture = cells[0]['capture']
        assert all(c['capture'] == capture for c in cells)
        assert capture['runner'] == 'NPUModelRunner'
        assert capture['speculator'] == ('AscendMTPSpeculator' if depth else 'NoneType')
        target = capture['managers']['target']
        engine_log = (mode / 'engine.log').read_text(encoding='utf-8', errors='replace')
        graph_gib = [float(item) for item in GRAPH_MEMORY.findall(engine_log)]
        # Opportunistic shapes seen as the three short batches evolve.
        # Task 5.5 drives each size in an independent run for both variants.
        observed = [dict(requests=n, target_tokens=n * (depth + 1),
                         captured=['FULL', n, n * (depth + 1), depth + 1] in target['captured'],
                         exact_dispatches=observed_exact[n], replays=observed_replay[n])
                    for n in range(1, 17)]
        reported[mode.name] = dict(status='PASS' if all(statuses) else 'INCOMPLETE', graph_memory_log_gib=graph_gib,
                                   observed_target_sizes=observed, cells=cells)
    return dict(stock_only=True, short_diagnostics=True, modes=reported)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    print(json.dumps(audit(p.parse_args().evidence), indent=2))
