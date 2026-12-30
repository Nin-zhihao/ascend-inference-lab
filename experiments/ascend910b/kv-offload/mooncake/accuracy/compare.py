import math
from itertools import zip_longest
from statistics import mean


def compare(a, b):
    left, right = a['output_token_ids'], b['output_token_ids']
    first = next((i for i, (x, y) in enumerate(zip_longest(left, right), 1) if x != y), None)
    n = min(len(left), len(right), first or len(left))
    if not n or len(a['top_k']) != len(left) or len(b['top_k']) != len(right):
        raise ValueError('missing token scores')
    overlaps, errors, bad = [], [], []
    for i in range(n):
        x, y = a['top_k'][i], b['top_k'][i]
        if min(len(x), len(y)) < 10 or not all(math.isfinite(v) for v in (*x.values(), *y.values())):
            raise ValueError('invalid Top10')
        rank = lambda d: sorted(d, key=d.get, reverse=True)[:10]
        p, q = rank(x), rank(y)
        if f'token_id:{left[i]}' not in q[:5] or f'token_id:{right[i]}' not in p[:5]:
            bad.append(i + 1)
        common = set(p).intersection(q)
        overlaps.append(len(common) / 10)
        errors.extend(abs(x[t] - y[t]) for t in common)
    return dict(first_difference=first, exact=first is None, compared=n,
                top1=sum(x == y for x, y in zip(left[:n], right[:n])) / n,
                bidirectional_top5=not bad, top5_misses=bad, top10_overlap=mean(overlaps),
                logprob_mae=mean(errors) if errors else None)


def evaluate(golden, control, candidate):
    ref = control or golden
    diff = compare(ref, candidate)
    delta = candidate['score'] - ref['score']
    drift = control is not None and control['score'] != golden['score']
    warn = (drift or delta or not diff['exact'] or diff['top10_overlap'] < 1 or not diff['bidirectional_top5']
            or any(r['finish_reason'] == 'length' or r.get('timeout') for r in (golden, ref, candidate)))
    return dict(status='FAIL' if control and delta < 0 else 'WARN' if warn else 'PASS',
                golden_score=golden['score'], control_score=control['score'] if control else None,
                candidate_score=candidate['score'], delta_control=delta if control else None,
                delta_golden=candidate['score'] - golden['score'], regression=delta < 0,
                lost_correct=ref['score'] == 100 and delta < 0, gained_correct=ref['score'] < 100 == candidate['score'],
                truncated=candidate['finish_reason'] == 'length', comparison=diff)


def select_retries(results):
    def priority(r):
        diff = r.get('comparison', {})
        return (not r.get('error'), diff.get('first_difference') or 10**9,
                not r.get('regression'), diff.get('top10_overlap', 1))
    eligible = [r for r in results if r['status'] in ('WARN', 'FAIL')]
    return list(dict.fromkeys(r['sample_id'] for r in sorted(eligible, key=priority)))[:4]


def resolve(original, repeats):
    if original.get('error') or not repeats:
        return original['status']
    states = {r['status'] for r in repeats}
    if 'INVALID' in states:
        return 'INVALID'
    if {r.get('mode') for r in repeats if r['status']=='FAIL'} == {'serial','concurrent'}:
        return 'FAIL'
    return 'FLAKY' if states == {'PASS'} else 'WARN'
