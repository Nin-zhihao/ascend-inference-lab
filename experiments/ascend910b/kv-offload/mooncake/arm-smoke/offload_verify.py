"""Exercise real Mooncake eviction before replaying the two frozen failures."""
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen

from split_focus import metrics, post, reset_local


def read_bytes():
    # Keep stable per-process counters, not host-wide activity.
    result = {}
    for path in Path('/proc').glob('[0-9]*/io'):
        try:
            fields = dict(line.split(': ') for line in path.read_text().splitlines())
            name = path.with_name('comm').read_text().strip()
            result[f'{path.parent.name}:{name}'] = int(fields['read_bytes'])
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return result


def cool_buckets():
    sizes = []
    for path in Path('/kv/rank_0').glob('*.bucket'):
        with path.open('rb') as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            sizes.append(os.fstat(f.fileno()).st_size)
    return dict(files=len(sizes), bytes=sum(sizes))


def ask(k, x, kind, salt, serial=True):
    idx = x['id']
    prompt = x['prefix']
    prime = kind == 'prime'
    if not prime:
        history = json.loads(Path(f'/case{k}/group-0/history.json').read_text())[str(idx)]
        prompt = prompt + history + x['question']
    assert len(prompt) == 1024*k - (256 if prime else 0)
    body = dict(model='/model', prompt=prompt, temperature=0, max_tokens=16 if prime else 32,
                return_token_ids=True, cache_salt=salt)
    if not prime:
        body.update(logprobs=10, return_tokens_as_token_ids=True, ignore_eos=True)
    before = metrics() if serial else None
    io = read_bytes() if serial else {}
    start = time.time()
    reply = post('v1/completions', **body)
    end = time.time()
    answer = reply['choices'][0]
    row = dict(k=k, sample=idx, label=kind, start=1, request=reply['id'], salt=salt,
               prompt=len(prompt), digest=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
               begin=start, end=end, ids=answer['token_ids'])
    if not prime:
        row.update(top=answer['logprobs']['top_logprobs'], retrieval=answer['text'].strip().startswith(x['key']))
    if not serial:
        return row
    reads = {p: v-io[p] for p, v in read_bytes().items() if p in io and v != io[p]}
    delta = {key: val-before.get(key, 0) for key, val in metrics().items()}
    row.update(read_bytes=reads, metrics=delta)
    print(json.dumps(row), flush=True)
    assert delta['local_cache_hit'] == 0 and delta['local_compute'] + delta['external_kv_transfer'] == len(prompt)
    assert (delta['external_kv_transfer'] > 0) == (kind == 'restore'), delta


def batch(inputs, salts, kind):
    # Concurrent requests share one metrics window; never assign it per request.
    before = metrics()
    io = read_bytes()
    peak = 0
    with ThreadPoolExecutor(8) as pool:
        jobs = [pool.submit(ask, 64, inputs[key], kind, salt, False) for key, salt in salts.items()]
        while wait(jobs, timeout=.2).not_done:
            with urlopen('http://127.0.0.1:18082/metrics', timeout=10) as response:
                counts = re.findall(r'^vllm:num_requests_running\{[^}]*\} (\S+)', response.read().decode(), re.M)
            peak = max(peak, sum(map(float, counts)))
        for job in jobs:
            print(json.dumps(job.result()), flush=True)
    reads = {p: v-io[p] for p, v in read_bytes().items() if p in io and v != io[p]}
    delta = {key: val-before.get(key, 0) for key, val in metrics().items()}
    print(json.dumps(dict(label=kind+'-totals', metrics=delta, read_bytes=reads, peak=peak)), flush=True)


def run():
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    cases = [(64, 24), (16, 32)]
    # Seven more real histories exceed the 6 GB host pool without a matrix run.
    if len(sys.argv) == 3 and sys.argv[1] == 'isolate':
        with Path('/inputs/64k.jsonl').open() as f:
            x = next(item for item in map(json.loads, f) if item['id'] == 24)
        reset_local()
        print(json.dumps(dict(label='cool', k=64, **cool_buckets())), flush=True)
        time.sleep(5)
        ask(64, x, 'restore', sys.argv[2])
        time.sleep(5)
        ask(64, x, 'fresh', f'isolated-{time.time_ns()}')
        return
    if sys.argv[1:] not in ([], ['batch']):
        raise SystemExit('use no arguments, batch, or isolate <sample 24 salt>')
    concurrent = bool(sys.argv[1:])
    seeds = [(64, i) for i in range(24, 32)]
    if not concurrent:
        seeds.insert(1, cases[1])
    inputs = {}
    for k in sorted({key[0] for key in seeds}):
        with Path(f'/inputs/{k}k.jsonl').open() as f:
            for x in map(json.loads, f):
                if (k, x['id']) in seeds:
                    inputs[k, x['id']] = x
    assert set(inputs) == set(seeds)
    nonce = time.time_ns()
    salts = {key: f'patched-{nonce}-{key[0]}-{key[1]}' for key in seeds}
    if concurrent:
        batch(inputs, salts, 'prime')
        time.sleep(12)
        reset_local()
        print(json.dumps(dict(label='cool', k=64, **cool_buckets())), flush=True)
        time.sleep(5)
        batch(inputs, salts, 'restore')
        time.sleep(5)
        batch(inputs, {key: salt+'-cold' for key, salt in salts.items()}, 'fresh')
        return
    for key in seeds:
        ask(key[0], inputs[key], 'prime', salts[key])
    time.sleep(12)
    reset_local()
    for key in cases:
        print(json.dumps(dict(label='cool', k=key[0], **cool_buckets())), flush=True)
        time.sleep(5)
        ask(key[0], inputs[key], 'restore', salts[key])
        time.sleep(5)  # isolate the 2-second Mooncake statistics windows
        ask(key[0], inputs[key], 'fresh', salts[key] + '-cold')


if __name__ == '__main__':
    run()
