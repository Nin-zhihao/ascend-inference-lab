"""Select a fixed fallback on tune traces and bound any two-arm selector on untouched held-out states."""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def analyze(root):
    contract = json.loads((root/'frozen/cost-table.json').read_bytes())
    previous = json.loads((root/'frozen/heldout.json').read_bytes())
    assert hashlib.sha256((root/'frozen/cost-table.json').read_bytes()).hexdigest() == previous['table_sha']
    prior = {(r['fixture'], r['prev']): r for r in previous['heldout']}
    states, seen, digests = {}, set(), {}
    for path in sorted((root/'measurements').glob('*.json')):
        raw = path.read_bytes(); r = json.loads(raw); ident = r['fixture_sha']
        assert r['split'] in ('tune', 'heldout') and ident not in seen
        assert all(r[k] == contract[k] for k in ('source_sha','image_sha','placement_sha'))
        assert r['observed_workers'] == contract['workers'] and r['rows'] in (8,16)
        seen.add(ident); digests[path.name] = hashlib.sha256(raw).hexdigest()
        for prev in ('P','H'):
            costs = {}
            for arm in ('P','H'):
                vs = r['samples_us'][prev+arm]
                assert len(vs) >= 100 and all(math.isfinite(v) and v>0 for v in vs)
                costs[arm] = statistics.median(vs)
            states.setdefault((r['split'],r['rows']), []).append((ident,prev,costs))
    results = {}
    for c in (8,16):
        tune = states['tune',c]; held = states['heldout',c]
        assert len(tune) == len(held) == 30
        totals = {arm: sum(costs[arm] for _,_,costs in tune) for arm in ('P','H')}
        default = min(totals,key=totals.get)
        sums = dict(P=0.,H=0.,oracle=0.,frozen_fallback=0.,original=0.)
        wins = dict(P=0,H=0,tie=0); unknown=0
        for ident,prev,costs in held:
            old = prior[ident,prev]
            assert all(math.isclose(costs[arm],old[arm]) for arm in ('P','H'))
            missing = old['reason']=='unmeasured'; unknown += missing
            choice = default if missing else old['choice']
            sums['P'] += costs['P']; sums['H'] += costs['H']; sums['original'] += costs[old['choice']]
            sums['frozen_fallback'] += costs[choice]; sums['oracle'] += min(costs.values())
            wins['tie' if costs['P']==costs['H'] else min(costs,key=costs.get)] += 1
        best = min(sums['P'],sums['H'])
        results[c]=dict(tune_states=len(tune),tune_sum_us=totals,fallback_from_tune=default,heldout_states=len(held),unmeasured_bins=unknown,heldout_wins=wins,heldout_sum_us=sums,original_vs_best_fixed=best/sums['original'],tune_fallback_vs_best_fixed=best/sums['frozen_fallback'],oracle_vs_best_fixed=best/sums['oracle'])
    return dict(source=contract['source_sha'],image=contract['image_sha'],backend=contract['backend'],table_sha=previous['table_sha'],rows=results,inputs=digests,scope='Diagnostic retrospective for fixed-residency synchronous P and historical H1, four workers. Two alternative initial states per route, not a running switching service. The oracle selects the fastest measured median with the same predecessor and zero decision overhead. No dispatch timing, calibrated H1 result, graph comparison or service gain implied.')


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
