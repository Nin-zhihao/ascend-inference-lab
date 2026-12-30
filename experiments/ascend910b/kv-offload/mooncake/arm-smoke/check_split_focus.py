"""Cross-check serial A/B responses against scheduler traces and stock outputs."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def compare(row, other):
    assert row['prompt'] == other['prompt'] and row['start'] == other['start']
    assert len(row['ids']) == len(other['ids'])
    first = next((i for i, (x, y) in enumerate(zip(row['ids'], other['ids'])) if x != y), None)
    n = min(len(row['top']), len(other['top']), first+1 if first is not None else len(row['ids']))
    return dict(first_difference=None if first is None else row['start'] + first,
                compared_scores=n, identical_top10=sum(x == y for x, y in zip(row['top'][:n], other['top'][:n])))


def verify(folder):
    log = (folder/'split-server.log').read_text(encoding='utf-8-sig')
    assert 'ACL graph replay is active' in log and 'num_spec_tokens=2' in log
    assert not any(s in log for s in ('BUFFER_OVERFLOW', 'KV load failed', 'Failed to load blocks', 'SSD read failed'))
    trace = defaultdict(list)
    for line in log.splitlines():
        if 'SPLIT_TRACE {' in line:
            rec = json.JSONDecoder().raw_decode(line.split('SPLIT_TRACE ', 1)[1])[0]
            trace[rec['label']].append(rec)
    native = {(r['k'],r['start']):r for r in rows(folder/'native-focus.jsonl')
              if r['label'] in ('fresh1','fresh12','retry16')}
    requests = {}
    for name in ('ab', 'cross', 'repeat', 'reverse'):
        file = folder/f'split-{name}.jsonl'
        for row in rows(file):
            assert row['label'] not in requests
            requests[row['label']] = row
    assert len(requests) == len(set(r['request'] for r in requests.values()))
    assert len(requests) == log.count('POST /v1/completions HTTP/1.1" 200 OK')
    assert set(requests) == set(trace), (requests.keys() ^ trace.keys())
    totals = (folder/'split-metrics.txt').read_text(encoding='utf-8-sig')
    for key in ('local_compute', 'local_cache_hit', 'external_kv_transfer', 'num_drafts',
                'num_draft_tokens', 'num_accepted_tokens'):
        count = sum(row['metrics'][key] for row in requests.values())
        metric = next(line for line in totals.splitlines() if key in line)
        assert count == float(metric.split()[-1]), key
    assert re.search(r'num_preemptions_total\{[^}]+\} 0\.0', totals)
    result = {}
    for label, row in requests.items():
        chunks = trace[label]
        assert len({c['request'] for c in chunks}) == 1
        assert chunks[0]['request'].startswith(row['request'] + '-'), label
        m = row['metrics']
        assert m['external_kv_transfer'] == chunks[0]['external'] and m['local_cache_hit'] == chunks[0]['local'], label
        pos = m['local_cache_hit'] + m['external_kv_transfer']
        for c in chunks:
            assert c['total'] == row['prompt'] and c['pos'] == pos and c['model'] == 'qwen3_5_moe', (label, c)
            pos += c['size']
        assert pos == row['prompt'] and sum(c['size'] for c in chunks) == m['local_compute']
        kind = label.split(':')[-1]
        if kind.startswith('fresh') or kind == 'prime':
            assert m['local_compute'] == row['prompt']
        if kind == 'restore':
            assert m['external_kv_transfer'] > 0 and not m['local_cache_hit']
        out = result[label] = dict(local=m['local_cache_hit'], external=m['external_kv_transfer'],
                                   chunks=[c['size'] for c in chunks])
        if kind == 'prime':
            continue
        assert row.get('retrieval', True) and len(row['ids']) == len(row['top']) == 33 - row['start']
        out['vs_native'] = compare(row, native[row['k'],row['start']])
        counterpart = label.rsplit(':',1)[0] + ':' + ('fresh12' if row['start']==12 else 'fresh')
        if kind in ('restore', 'external12', 'retry12') and counterpart in requests:
            out['vs_recompute'] = compare(row, requests[counterpart])
        out['steps'] = {}
        for step in ([10] if row['k']==64 else [11,15,25]):
            if row['start'] <= step <= row['last_comparable']:
                j = step - row['start']
                values = sorted(row['top'][j].values(), reverse=True)
                assert row['top'][j][f"token_id:{row['ids'][j]}"] == values[0]
                out['steps'][step] = dict(token=row['ids'][j], margin=round(values[0]-values[1], 6))
    for k in (16, 64):
        for trial in ('first', 'repeat'):
            pair = result[f'align:{k}:{trial}:restore']
            assert pair['vs_native']['first_difference'] is None
            assert pair['vs_recompute']['identical_top10'] == 32
            assert pair['vs_recompute']['first_difference'] is None
        assert requests[f'align:{k}:first:restore']['top'] == requests[f'align:{k}:repeat:restore']['top']
    assert result['align:64:cross:restore']['vs_native']['first_difference'] == 10
    assert requests['base:64:reverse:restore']['top'] == requests['align:64:first:restore']['top']
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
