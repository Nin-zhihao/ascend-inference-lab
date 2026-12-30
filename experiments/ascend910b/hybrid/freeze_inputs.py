"""Materialize or verify deterministic single-layer inputs shared by B0, P and K."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPLITS = {'tune': 678031, 'screen': 845093, 'accept': 951277}
CASES = [('single', 1), ('decode4', 4), ('decode8', 8), ('decode16', 16),
         ('hit', 16), ('cold_repeat', 16), ('cold_distinct', 16),
         ('boundary14', 14), ('overflow15', 15), ('mixed', 35), ('prefill', 4096)]
CASES += [(f'verify{n}', 3 * n) for n in range(1, 17)]
REFERENCE = ['round2/slot-freeze-242/freeze.json', 'round2/slot-freeze-242/w4-eager-candidate.json',
             'round2/attr-250.tar.gz', 'round2/attr-251.tar.gz', 'round2/MIGRATION-ATTRIBUTION.md',
             'migration-20261203/validate_target.py', 'migration-20261203/validation_record.json',
             'round2/w4-output-v3-manifest.json', 'round2/w4-native-232.json']


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_case(name, rows, seed, case_id):
    rng = np.random.default_rng(np.random.SeedSequence([seed, case_id]))
    experts = rng.permutation(256).astype('<i4')
    hot, cold = experts[:112], experts[112:]
    ids = np.array([rng.choice(experts, 8, replace=False) for _ in range(rows)])
    if name == 'hit':
        ids = np.array([rng.choice(hot, 8, replace=False) for _ in range(rows)])
    elif name == 'cold_repeat':
        ids = np.tile(cold[:8], (rows, 1))
    elif name in ('cold_distinct', 'boundary14', 'overflow15'):
        ids = cold[:rows * 8].reshape(rows, 8)
    weights = rng.uniform(.01, 1, size=ids.shape).astype('<f4')
    weights /= weights.sum(axis=1, keepdims=True)
    x = rng.standard_normal((rows, 2048), dtype=np.float32).view(np.uint32)
    bf16 = ((x + 0x7fff + ((x >> 16) & 1)) >> 16).astype('<u2')
    if name == 'mixed':
        lengths, starts = [32, 1, 1, 1], [0, 1024, 2048, 4096]
    elif name == 'prefill':
        lengths, starts = [rows], [0]
    elif name.startswith('verify'):
        lengths, starts = [3] * (rows // 3), [1024] * (rows // 3)
    else:
        lengths, starts = [1] * rows, [1024] * rows
    return {'hidden_bf16': bf16, 'ids': ids, 'weights': weights, 'slot_owner': hot,
                'row_req': np.repeat(np.arange(len(lengths), dtype='<i4'), lengths),
                'position': np.concatenate([np.arange(p, p+n, dtype='<i4') for n,p in zip(lengths, starts)])}


def freeze(out=None):
    records = {}
    for split, seed in SPLITS.items():
        for i, (name, rows) in enumerate(CASES):
            fields = make_case(name, rows, seed, i)
            assert all(len(set(row)) == 8 for row in fields['ids'])
            assert np.allclose(fields['weights'].sum(axis=1), 1)
            assert len(set(fields['slot_owner'])) == 112
            key = f'{split}/{name}'
            records[key] = {k: {'dtype': v.dtype.str, 'shape': list(v.shape),
                                'sha256': digest(v.tobytes('C'))} for k,v in fields.items()}
            if out is not None:
                path = out / (key + '.npz'); path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **fields)
    return {'layer': 0, 'seeds': SPLITS, 'numpy': np.__version__, 'cases': records,
            'references': {p: digest((ROOT.parent/p).read_bytes()) for p in REFERENCE}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, help='write replay archives after checking the freeze')
    parser.add_argument('--initialize', action='store_true')
    args = parser.parse_args()
    manifest = ROOT/'single-layer-freeze.json'
    actual = freeze()
    if args.initialize:
        with manifest.open('x', encoding='utf8') as handle:
            json.dump(actual, handle, indent=2)
    else:
        expected = json.loads(manifest.read_text(encoding='utf8'))
        assert actual['cases'] == expected['cases'] and actual['references'] == expected['references']
        assert actual['seeds'] == expected['seeds'] and actual['layer'] == expected['layer']
    if args.output:
        freeze(args.output)
    print(len(actual['cases']), 'single-layer cases;', len(actual['references']), 'reference files')
