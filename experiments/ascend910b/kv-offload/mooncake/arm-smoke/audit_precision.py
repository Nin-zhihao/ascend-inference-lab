"""只读复核 ARM E5：按原探针回放边界关联服务日志，不发起推理请求。"""
import itertools
import json
from pathlib import Path
import re
import sys


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def segments(scores):
    # verify_accuracy.score 在与参考不同的位置（含该位置）结束本次取样。
    start = 1
    for pos, row in enumerate(scores, 1):
        if row['token'] != row['ref'] or pos == len(scores):
            yield start, pos
            start = pos + 1


def probe_log(folder, length, outputs):
    lines = (folder/'server.log').read_text(encoding='utf8').splitlines()
    resets = [i for i, s in enumerate(lines) if 'POST /reset_prefix_cache?' in s]
    probes = read(folder/'quality.json')
    assert len(resets) == len(probes) == 3
    counters = []
    for i, line in enumerate(lines, 1):
        if line.startswith('batch_get_into_multi_buffers:'):
            gets = int(re.search(r'count=(\d+)', line)[1])
        match = re.match(r'SSD Read: (.*?), ops=(\d+)', line)
        if match and int(match[2]):
            counters.append(dict(line=i, gets=gets, ssd_volume=match[1], ssd_ops=int(match[2])))
    before = max(i for i, c in enumerate(counters) if c['line'] <= resets[0])
    assert counters[-1]['line'] > resets[-1] + 1
    results = []
    for probe, begin, end in zip(probes, resets, resets[1:] + [len(lines)]):
        calls = []
        lookup = re.compile(r'Total tokens (\d+), kvpool hit tokens: (\d+), need to load: (\d+)')
        pending = None
        for i in range(begin, end):
            hit = lookup.search(lines[i])
            if hit:
                assert pending is None
                pending = tuple(map(int, hit.groups()))
            if 'POST /v1/completions ' in lines[i]:
                assert '200 OK' in lines[i]
                calls.append((i+1, pending))
                pending = None
        idx = probe['id']
        reference = outputs['GMS1'][idx][:32]
        item = dict(id=idx, finish=probe['finish'], correct=probe['correct'], differences=[])
        for side in ('external', 'cold'):
            scores = probe[side+'_scores']
            assert len(scores) == 32 and [s['ref'] for s in scores] == reference
            spans = []
            for first, last in segments(scores):
                post, plan = calls.pop(0)
                prompt = length + first - 1
                total, hit, load = plan or (prompt, 0, 0)
                assert total == prompt and 0 <= load <= hit <= total
                spans.append(dict(start=first, end=last, post_line=post, prompt=prompt,
                                  planned_external=load, inferred_local=hit-load, inferred_compute=total-hit))
            # 单次来源是从调度日志推算，逐侧汇总必须与独立的服务计数器一致。
            for key, field in [('external_kv_transfer','planned_external'), ('local_cache_hit','inferred_local'),
                               ('local_compute','inferred_compute')]:
                assert sum(s[field] for s in spans) == probe[side][key]
            item[side] = spans
        # 最后是允许自然停止的请求，以及下一样本（若有）的建缓存请求。
        assert len(calls) == (1 if end == len(lines) else 2)
        for j, (x, y) in enumerate(zip(probe['external_scores'], probe['cold_scores'])):
            if x['token'] == y['token']:
                continue
            diff = dict(step=j+1, ref=reference[j], same_prefix_outputs={
                arm: seq[idx][j] for arm, seq in outputs.items() if seq[idx][:j] == reference[:j]})
            for side, score in [('external',x), ('cold',y)]:
                tops = sorted(score['top'].items(), key=lambda p: -p[1])
                assert tops[0][0] == 'token_id:'+str(score['token'])
                diff[side] = dict(token=score['token'], margin=tops[0][1]-tops[1][1],
                                  start=next(s['start'] for s in item[side] if s['start'] <= j+1 <= s['end']))
            item['differences'].append(diff)
        assert probe['top1'] == 32-len(item['differences'])
        results.append(item)
    window = counters[before:]
    return dict(sampled_before=window[0], sampled_after=window[-1],
                ssd_ops_range=[min(c['ssd_ops'] for c in window), max(c['ssd_ops'] for c in window)],
                snapshots=len(window), probes=results)


def audit(queue, k):
    outputs, folders = {}, {}
    history = None
    for marker in sorted(queue.glob(f'E5-{k}k-*')):
        folder = (queue.parent/marker.read_text().strip()).resolve()
        assert folder.parent == queue.parent.resolve()
        row = read(folder/'summary.json')
        assert row['id'] == marker.name and row['run'] == folder.name and not row['errors']
        assert row['tokens'] == k*1024 and row['target_seen'] and not row['preemptions']
        if row['arm'] == 'GM':
            assert row['local_compute'] == row['tokens']*row['n'] and not row['external_kv_transfer']
        tag = row['arm']+str(row['round'])
        folders[tag] = folder
        groups = [folder/f'group-{i}' for i in range(row['groups'])]
        frozen = [read(g/'history.json') for g in groups]
        if history is None:
            history = frozen
        assert history == frozen
        replies = {}
        for g in groups:
            for line in (g/'requests.jsonl').read_text().splitlines():
                r = json.loads(line)
                if r['phase'] == 'follow':
                    assert r['id'] not in replies and len(r['ids']) == 1024 and r['correct']
                    replies[r['id']] = r['ids']
        assert len(replies) == row['n']
        outputs[tag] = replies
    assert set(outputs) == {a+str(i) for a in ['GM','GMS'] for i in [1,2,3]}
    comparisons = {}
    for a, b in itertools.combinations(outputs, 2):
        if a[:-1] != b[:-1] and a[-1] != b[-1]:
            continue
        assert outputs[a].keys() == outputs[b].keys()
        pairs = [(v,outputs[b][idx]) for idx,v in outputs[a].items()]
        comparisons[a+' vs '+b] = dict(n=len(pairs), equal_first_32=sum(x[:32]==y[:32] for x,y in pairs),
                                       equal_full=sum(x==y for x,y in pairs))
    return dict(runs={a:p.name for a,p in folders.items()}, free_generation=comparisons,
                **probe_log(folders['GMS1'], k*1024, outputs))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('请勿禁用证据一致性检查')
    queue = Path(sys.argv[1]).resolve(strict=True)
    print(json.dumps({str(k)+'K':audit(queue,k) for k in (16,64)}, indent=2))
