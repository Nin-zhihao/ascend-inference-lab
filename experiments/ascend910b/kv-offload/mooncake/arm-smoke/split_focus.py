"""Serial, fixed-input repro for the ARM MTP2 + Graph scheduler patch."""
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from native_focus import metrics


def post(endpoint, **body):
    req = Request('http://127.0.0.1:18082/' + endpoint, json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    try:
        with urlopen(req, timeout=240) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(exc.read()[:500]) from exc


def reset_local():
    for _ in range(30):
        time.sleep(.5)
        if post('reset_prefix_cache?reset_external=false')['success']:
            return
    raise RuntimeError('local reset failed')


def run(k, mode, trial, prime_mode=None, restore_only=False):
    idx = {16: 32, 64: 24}[k]
    folder = Path(f'/case{k}')
    record = next(q for q in json.loads((folder/'quality.json').read_text()) if q['id'] == idx)
    ref = [s['ref'] for s in record['cold_scores']]
    assert ref == [s['ref'] for s in record['external_scores']]
    with Path(f'/inputs/{k}k.jsonl').open() as f:
        x = next(item for item in map(json.loads, f) if item['id'] == idx)
    history = json.loads((folder/'group-0/history.json').read_text())[str(idx)]
    prompt = x['prefix'] + history + x['question']
    assert len(prompt) == 1024*k
    salt = f'focus-{time.time_ns()}'

    def ask(kind, namespace, start=1):
        prime = kind == 'prime'
        ids = x['prefix'] if prime else prompt + ref[:start-1]
        active = prime_mode if prime and prime_mode else mode
        label = f'{active}:{k}:{trial}:{kind}'
        Path('/tmp/focus-mode').write_text(label)
        body = dict(model='/model', prompt=ids, temperature=0, max_tokens=16 if prime else 33-start,
                    return_token_ids=True, cache_salt=salt + namespace)
        if not prime:
            body.update(logprobs=10, return_tokens_as_token_ids=True, ignore_eos=True)
        before = metrics()
        reply = post('v1/completions', **body)
        after = metrics()
        delta = {key: val - before.get(key, 0) for key, val in after.items()}
        answer = reply['choices'][0]
        tokens = answer['token_ids']
        out = dict(k=k, sample=idx, label=label, start=start, request=reply['id'], prompt=len(ids),
                   metrics=delta, ids=tokens)
        if not prime:
            assert len(tokens) == 33-start
            out['top'] = answer['logprobs']['top_logprobs']
            out['last_comparable'] = next((j for j,t in enumerate(tokens,start) if t != ref[j-1]), 32)
            if start == 1:
                out['retrieval'] = answer['text'].strip().startswith(x['key'])
        print(json.dumps(out), flush=True)
        local, external = delta['local_cache_hit'], delta['external_kv_transfer']
        assert local + external + delta['local_compute'] == len(ids)
        if kind.startswith('fresh') or prime:
            assert local == external == 0, (label, delta)
        if kind == 'restore':
            assert external > 0 and local == 0, (label, delta)
        return out

    ask('prime', 'external')
    reset_local()
    ask('restore', 'external')
    if restore_only:
        return
    if k == 16:
        ask('external12', 'external', 12)
    ask('fresh', 'cold')
    if k == 16:
        # Deliberately reproduce the old mixed-cache retry, then isolate it.
        ask('retry12', 'cold', 12)
        ask('retry16', 'cold', 16)
        ask('fresh12', 'independent', 12)


if __name__ == '__main__':
    if sys.argv[1:] == ['cross']:
        run(64, 'align', 'cross', prime_mode='base', restore_only=True)
    elif sys.argv[1:] == ['reverse']:
        run(64, 'base', 'reverse', prime_mode='align', restore_only=True)
    elif sys.argv[1:] == ['repeat']:
        for length in (64, 16):
            run(length, 'align', 'repeat')
    else:
        assert len(sys.argv) == 1
        for length in (64, 16):
            for branch in ('base', 'align'):
                run(length, branch, 'first')
