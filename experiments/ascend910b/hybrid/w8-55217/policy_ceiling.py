"""How much can a perfect binary picker save on the frozen service traces?"""
import argparse
import json
from pathlib import Path


def ceiling(records):
    groups={}
    for c in (8,16):
        rows=[r for r in records if r['c']==c]
        if len(rows)!=30 or len({(r['fixture'],r['prev']) for r in rows})!=30:
            raise ValueError('incomplete held-out predecessors')
        for prev in ('P','H','both'):
            subset=[r for r in rows if prev=='both' or r['prev']==prev]
            sums={k:sum(r[k] for r in subset) for k in ('P','H')};oracle=sum(min(r['P'],r['H']) for r in subset)
            groups[f'C{c}/{prev}']=dict(conditions=len(subset),fixed_us=sums,oracle_us=oracle,upper_speedup=min(sums.values())/oracle,hybrid_wins=sum(r['H']<r['P'] for r in subset))
    return dict(groups=groups,scope='Ex-post upper bound with identical entry state on each frozen fixture and zero selector cost. Different cache placement, future state effects, other backends and service scheduling are outside this bound.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('heldout',type=Path);print(json.dumps(ceiling(json.loads(p.parse_args().heldout.read_bytes())['heldout']),indent=2))
