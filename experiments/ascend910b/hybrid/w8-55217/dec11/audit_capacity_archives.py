"""Reconstruct completed eager G4 cells from archived SSE events, scheduler logs and counters."""
import argparse
import collections
import hashlib
import json
import math
import re
import statistics
import tarfile
from pathlib import Path


COUNTER = re.compile(r'^(sglang:num_retracted_requests_total(?:\{[^\n]*?\})?)\s+([0-9.eE+\-]+)(?:\s.*)?$', re.M)
DECODE = re.compile(r'Decode batch, #running-req: (\d+).*?npu graph: (True|False).*?#queue-req: (\d+)')


def check_cell(bundle, folder, envelope):
    def read(name):
        return bundle.extractfile(f'{folder}/{name}').read()

    header = json.loads(read('cell.json'))
    c = header['c']
    times = collections.defaultdict(list)
    starts, ends = [], []
    rows = [json.loads(line) for line in read('requests.jsonl').splitlines()]
    n = len(rows)
    assert n == header['requests'] == max(30, 5*c)
    assert sorted(r['seq'] for r in rows) == list(range(n))
    for r in rows:
        events = r['events']
        assert r['ok'] and r['finish'] == 'length' and re.fullmatch('[0-9a-f]{64}', r['ids_sha256'])
        assert r['usage']['prompt_tokens'] == 8192 and r['usage']['completion_tokens'] == r['received'] == 1024
        assert all(type(count) is int and count > 0 for _, count in events) and sum(count for _, count in events) == 1024
        stamps = [r['start'], *(t for t, _ in events), r['end']]
        assert all(math.isfinite(t) for t in stamps) and all(x <= y for x, y in zip(stamps, stamps[1:]))
        for key, value in [('ttft', stamps[1]-stamps[0]), ('tpot_ms', 1000*(stamps[-2]-stamps[1])/1023), ('e2e', stamps[-1]-stamps[0])]:
            assert math.isclose(value, r[key], abs_tol=1e-7)
            times[key].append(value)
        starts.append(stamps[0]); ends.append(stamps[-1])
    p95 = {k: statistics.quantiles(v, n=100, method='inclusive')[94] for k, v in times.items()}
    assert all(math.isclose(value, header['p95'][k]) for k, value in p95.items())
    server = read('server-window.log').decode()
    steps = DECODE.findall(server)
    assert steps and all(mode == 'False' for _, mode, _ in steps)
    shape = collections.Counter(s for s, _, _ in steps)
    queue = collections.Counter(int(q) for _, _, q in steps)
    assert shape == header['actual'] and header['full'] == (str(c) in shape)
    before, after = [{k: float(v) for k, v in COUNTER.findall(read(f'{phase}.metrics').decode())} for phase in ('before', 'after')]
    assert before.keys() <= after.keys() and all(v >= before.get(k, 0) for k, v in after.items())
    delta = sum(after.values()) - sum(before.values()); retract_log = sum(map(int, re.findall(r'#retracted_reqs: (\d+)', server)))
    assert delta == header['counter_delta'] and retract_log == header['retract_log'] and max(delta, retract_log) == header['retractions_observed']
    wall = max(ends)-min(starts)
    failed = [k for k in p95 if p95[k] > envelope[k]]
    return dict(c=c, requests=n, actual=shape, decode_waiting_requests=queue, committed_tok_s=n*1024/wall, wall_s=wall, p95=p95, exceeded=failed, passes=bool(header['full'] and not max(delta, retract_log) and not failed), container=header['container'], image=header['image'], client=header['client_sha'], population=header['population_sha'])


def audit(root):
    envelope = json.loads((root/'anchor-audit.json').read_bytes())['envelope']
    runs, digests = {}, {}
    for path in sorted(root.glob('scan-*.tar.gz')):
        with path.open('rb') as stream:
            digests[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        with tarfile.open(path) as bundle:
            for name in bundle.getnames():
                if name.endswith('/cell.json'):
                    run = name.split('/')[0]
                    cell = check_cell(bundle, name.rsplit('/', 1)[0], envelope)
                    slot = runs.setdefault(run, {})
                    assert cell['c'] not in slot
                    slot[cell['c']] = cell
    assert runs
    for cells in runs.values():
        assert len({(r['image'], r['container'], r['client']) for r in cells.values()}) == 1
    return dict(envelope=envelope, archive_sha256=digests, runs=runs, scope='Completed archived eager G4 cells only. G4 capacity and G3 throughput acceptance use separate protocols.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2, sort_keys=True))
