"""Replay common decode windows and causal prompt-based handoff without NPU access."""
import hashlib, io, json, sys, tarfile
from collections import Counter
from pathlib import Path
from causal_cold_routes import ids_from_trace
from replay_prefill_handoff import placement

ROOT = Path(__file__).resolve().parent / 'evidence'


def window(path, c, length=256, lo=32, hi=224):
    raw = path.read_bytes()
    rows = sorted(map(json.loads, raw.splitlines()), key=lambda r: r['seq'])
    assert rows and 0 < lo < hi <= length and len(rows) % c == 0
    assert [r['seq'] for r in rows] == list(range(len(rows)))
    times, counts = [], []
    for i in range(0, len(rows), c):
        stamps = []
        for r in rows[i:i+c]:
            assert r['ok'] and r['received'] == length and r['finish'] == 'length'
            ts = [t for t, n in r['events'] for _ in range(n)]
            assert len(ts) == length and ts == sorted(ts) and r['start'] <= ts[0] <= ts[-1] <= r['end']
            stamps.append(ts)
        a = max(t[lo-1] for t in stamps)
        b = min(t[hi-1] for t in stamps)
        assert b > a and (not times or a >= last_end), 'not independent full waves'
        last_end = b
        times.append(b-a)
        counts.append(sum(a < t <= b for ts in stamps for t in ts))
    wall = max(r['end'] for r in rows) - min(r['start'] for r in rows)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), full_tok_s=len(rows)*length/wall,
                interval=[lo, hi], common_tok_s=sum(counts)/sum(times),
                wave_tok_s=[n/t for n,t in zip(counts,times)], events_per_window=counts)


def simulate(prompt, steps, k, hot, protect=False):
    slots = placement(prompt, k)[0]
    initial = set(slots) - {-1}
    if hot and not protect:
        desired = set(sorted(hot, key=lambda e: (-hot[e], e))[:k])
        free = sorted((i for i,e in enumerate(slots) if e not in desired), key=lambda i: (slots[i] >= 0, i))
        for i,e in zip(free, sorted(desired-initial)):
            slots[i] = e
        assert desired <= set(slots)
    setup = len((set(slots)-{-1})-initial)
    age = dict.fromkeys(set(slots)-{-1}, 0)
    demand = []
    for tick, ids in enumerate(steps, 1):
        needed = set(ids)
        missing = [e for e in dict.fromkeys(ids) if e not in age]
        # Break ties among untouched prefill rows only; never evict a current route.
        def rank(i):
            e = slots[i]
            return age.get(e, -1), hot[e] if protect and age.get(e)==0 else 0, i
        free = sorted((i for i,e in enumerate(slots) if e not in needed), key=rank)
        assert len(missing) <= len(free)
        for i,e in zip(free, missing):
            age.pop(slots[i], None)
            slots[i] = e
        age.update(dict.fromkeys(needed, tick))
        assert needed <= set(slots) and len(age) == len(set(slots)-{-1}) <= k
        demand.append(len(missing))
    return Counter(setup=setup, first=demand[0], first8=sum(demand[:8]), decode=sum(demand), total=setup+sum(demand))


def replay():
    oracle = ROOT/'paging-oracle'
    frozen = json.loads((oracle/'heldout.json').read_bytes())
    plan = (ROOT/'host-budget.2nejYv/plan.json').read_bytes()
    assert hashlib.sha256(plan).hexdigest() == '5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'
    slots = json.loads(plan)['slots']
    raw = (ROOT/'route-freeze.RAtUN2/route-inputs.json').read_bytes()
    lengths = {x['case']:len(x['input_ids']) for x in json.loads(raw)['splits']['heldout']}
    digest = hashlib.sha256()
    result = {}
    with tarfile.open(oracle/'routes.tar') as tar:
        seal = json.load(tar.extractfile('seal.json'))
        assert hashlib.sha256(raw).hexdigest() == seal['input_sha'] and not seal['mtp']
        records = list(map(json.loads, tar.extractfile('actual-steps.jsonl')))
        for c in (8,16):
            name = f'heldout-c{c}'
            batch, = [b for b in seal['batches'] if b['split']=='heldout' and b['concurrency']==c]
            sizes = [lengths[x] for x in batch['cases']]
            trace = [[] for _ in slots]
            for s in records:
                if s['batch'] != name:
                    continue
                for layer, seq in enumerate(trace):
                    fn = f"{name}.l{layer:02}.s{s['step']:03}.pt"
                    data = tar.extractfile(fn).read()
                    digest.update(fn.encode()); digest.update(hashlib.sha256(data).digest())
                    ids = ids_from_trace(io.BytesIO(data))
                    assert (not seq and s['mode']=='EXTEND' and len(ids)==sum(sizes)) or (seq and s['mode']=='DECODE' and len(ids)==c)
                    seq.append(ids.ravel().tolist())
            assert len(trace[0])-1 == 72
            arms = {}
            for tail,protect in ((0,False),(512,False),(64,False),(512,True),(64,True)):
                total = Counter()
                for k,(prompt,*steps) in zip(slots,trace):
                    if k == 256:
                        continue
                    freq = Counter(); offset = 0
                    for n in sizes:
                        freq.update(prompt[(offset+max(0,n-tail))*8:(offset+n)*8]); offset += n
                    total.update(simulate(prompt,steps,k,freq,protect))
                arms[('protect-' if protect else '')+str(tail)] = dict(total)
            assert arms['0']['decode'] == frozen['counts'][name]['lru']
            result[name] = dict(lengths=sizes, rows=arms)
    assert digest.hexdigest()==frozen['route_sha']
    return result


if __name__ == '__main__':
    if len(sys.argv)>1:
        print(json.dumps(window(Path(sys.argv[1]),int(sys.argv[2])),indent=2))
    else:
        base = ROOT/'v2-dec11-qualification'
        service = {k:window(base/run/'requests.jsonl',8,128,32,96) for k,run in
                   [('base','same-c8-graph-base.eLatxi'),('gather','same-c8-graph-gather.jedgue')]}
        print(json.dumps(dict(service=service,placement=replay()),indent=2))
