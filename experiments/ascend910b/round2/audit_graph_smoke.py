"""Independently classify original ACL graph dispatch and confirmed replay."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def counters(path):
    data = Counter()
    names = {'num_drafts', 'num_draft_tokens', 'num_accepted_tokens'}
    prefix = 'vllm:spec_decode_'
    for line in path.read_text().splitlines():
        if not line.startswith(prefix):
            continue
        metric, value = line.split(maxsplit=1)
        name = metric.split('{')[0].removeprefix(prefix).removesuffix('_total')
        if name in names and '_total{' in metric:
            data[name] += int(float(value))
    return data


def audit(root, phase):
    previous = Counter()
    output = []
    for size in range(1, 17):
        label = f'{phase}-c{size}'
        captured = read(root / f'{label}-captured.json')
        rows = read(root / f'{label}-graphs.json')['rows']
        summary = read(root / label / 'summary.json')
        assert summary['valid'] == size and summary['failed'] == 0
        total = counters(root / f'{label}-metrics.txt')
        delta = dict(total - previous)
        assert total['num_draft_tokens'] >= previous['num_draft_tokens']
        assert 0 < delta['num_accepted_tokens'] <= delta['num_draft_tokens']
        previous = total
        by_kind = defaultdict(Counter)
        matches = defaultdict(Counter)
        for row in rows:
            stage, count = row['stage'], row['count']
            if row['event'] == 'replay':
                by_kind[stage]['replay'] += count
                if row['capture_requests'] == size:
                    matches[stage]['replay_for_n'] += count
                continue
            if row['mode'] != 'FULL':
                kind = 'eager_or_piecewise'
            elif (row['actual_requests'], row['actual_tokens']) == (row['capture_requests'], row['capture_tokens']):
                kind = 'exact_full_dispatch'
            else:
                kind = 'padded_full_dispatch'
            by_kind[stage][kind] += count
            width = 1 if stage == 'draft_decode' else 3
            if row['actual_requests'] == size and row['actual_tokens'] == size * width and row['actual_uniform'] == width:
                matches[stage][kind] += count
        coverage = {stage: arr['captured'] for stage, arr in captured['managers'].items()}
        output.append(dict(concurrency=size, runner=captured['runner'], speculator=captured['speculator'],
                           summary=summary, spec_decode_delta=delta, capture=coverage,
                           dispatch=dict(by_kind), requested_uniform=dict(matches),
                           target_exact_replayed=matches['target']['exact_full_dispatch'] > 0
                           and matches['target']['replay_for_n'] > 0,
                           draft_decode_exact_replayed=matches['draft_decode']['exact_full_dispatch'] > 0
                           and matches['draft_decode']['replay_for_n'] > 0))
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    p.add_argument('--phase', default='round2-b0-graph-mtp2-222')
    args = p.parse_args()
    print(json.dumps(audit(args.evidence, args.phase), indent=2))
