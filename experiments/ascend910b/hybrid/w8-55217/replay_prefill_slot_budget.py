"""Replay fit and held-out separately for a fixed HBM budget including all prefill waves."""

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

from causal_cold_routes import ids_from_trace
from replay_slot_budget import ROW, WIDTHS, allocate, misses


OLD_SHA = '5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'


def curves(archive, split):
    result = {}
    digest = hashlib.sha256()
    with tarfile.open(archive) as ar:
        records = [json.loads(s) for s in ar.extractfile('actual-steps.jsonl').read().splitlines()]
        seal = json.load(ar.extractfile('seal.json'))
        assert seal['mtp'] is False and seal['new_tokens'] == 72
        for c in (8, 16):
            name = f'{split}-c{c}'
            sequence = [r for r in records if r['batch'] == name]
            layers = [[] for _ in range(40)]
            for r in sequence:
                for layer, steps in enumerate(layers):
                    filename = f"{name}.l{layer:02}.s{r['step']:03}.pt"
                    raw = ar.extractfile(filename).read()
                    digest.update(filename.encode()); digest.update(hashlib.sha256(raw).digest())
                    ids = ids_from_trace(io.BytesIO(raw)).ravel().tolist()
                    steps.append((r['mode'], ids))
            values = []
            for steps in layers:
                pref = [ids for mode, ids in steps if mode == 'EXTEND']
                dec = [ids for mode, ids in steps if mode == 'DECODE']
                assert len(dec) == 72 and all(len(ids) == 8*c for ids in dec)
                assert [s[0] for s in steps] == ['EXTEND']*len(pref) + ['DECODE']*72
                assert pref and all(len(v) > max(WIDTHS) for v in pref)
                # Every host fallback invalidates all old ownership before admission.
                # Only the last wave's published slots are visible to the next decode.
                pre = sum(len(set(v)) for v in pref)
                values.append({**{k:(pre, misses([pref[-1], *dec], [], k)[0]) for k in WIDTHS}, 256:(0,0)})
            result[c] = values
    return result, digest.hexdigest()


def counts(arr, slots):
    return [sum(l[k][i] for k,l in zip(slots,arr,strict=True)) for i in (0,1)]


def main(a):
    raw = a.original.read_bytes(); assert hashlib.sha256(raw).hexdigest() == OLD_SHA
    old = json.loads(raw); orig = old['slots']; assert sum(orig) == 6400
    if a.mode == 'fit':
        tune, sha = curves(a.archive,'tune'); assert sha == old['training_routes_sha']
        # Each real C8 and C16 workload contributes the bytes of one full sequence.
        cost = [{k:sum(sum(tune[c][l][k]) for c in (8,16)) for k in (*WIDTHS,256)} for l in range(40)]
        chosen = allocate(cost,6400)
        return dict(original=OLD_SHA,training_routes_sha=sha,slots=chosen,slot_histogram=Counter(chosen),
                    objective='sum of six-field prefill plus 72-step LRU decode admissions, one tune run each at C8/C16; exact 6400-slot budget')
    fit = json.loads(a.frozen.read_bytes()); sel=fit['slots']; assert fit['original']==OLD_SHA and sum(sel)==6400
    test,sha=curves(a.archive,'heldout'); priority=json.loads(a.oracle.read_bytes())['by_workload']; out={}
    for c,arr in test.items():
        base = counts(arr,orig); new=counts(arr,sel); assert base[1] == priority[f'heldout-c{c}']['lru_rows']
        out[c]=dict(original_prefill_decode_rows=base,proposed_prefill_decode_rows=new,
                    prefill_fraction_saved=1-new[0]/base[0],decode_fraction_saved=1-new[1]/base[1],
                    total_fraction_saved=1-sum(new)/sum(base),payload_bytes_saved=ROW*(sum(base)-sum(new)))
    return dict(heldout_routes_sha=sha, frozen_plan_sha=hashlib.sha256(a.frozen.read_bytes()).hexdigest(),
                row_bytes=ROW, heldout=out,scope='Offline six-field demand bytes on fixed service routes. More native layers may reduce launches and host locked memory. Numerical parity, net HBM, exposed copy time and throughput require requalification.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','evaluate']);p.add_argument('archive',type=Path);p.add_argument('original',type=Path);p.add_argument('--frozen',type=Path);p.add_argument('--oracle',type=Path)
    print(json.dumps(main(p.parse_args()),indent=2))
