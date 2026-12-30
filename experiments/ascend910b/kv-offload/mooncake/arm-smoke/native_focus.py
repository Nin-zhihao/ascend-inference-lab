"""Replay the two E5 failures on the stock image, without a KV connector."""
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen


def metrics():
    with urlopen('http://127.0.0.1:18082/metrics', timeout=10) as response:
        text = response.read().decode()
    sources = {key: int(float(value)) for key, value in re.findall(
        r'^vllm:prompt_tokens_by_source_total\{[^\n]*source="(\w+)"[^}]*\} (\S+)', text, re.M)}
    for key in ('num_drafts', 'num_draft_tokens', 'num_accepted_tokens'):
        values = re.findall(r'^vllm:spec_decode_' + key + r'_total\{[^}]*\} (\S+)', text, re.M)
        sources[key] = sum(int(float(value)) for value in values)
    return sources


def run(k, idx, nonce):
    root = Path(f'/case{k}')
    record = next(r for r in json.loads((root/'quality.json').read_text()) if r['id'] == idx)
    history = json.loads((root/'group-0/history.json').read_text())[str(idx)]
    with Path(f'/inputs/{k}k.jsonl').open() as f:
        x = next(item for item in map(json.loads, f) if item['id'] == idx)
    prompt = x['prefix'] + history + x['question']
    assert len(prompt) == k * 1024
    ref = [p['ref'] for p in record['cold_scores']]
    assert ref == [p['ref'] for p in record['external_scores']]

    def ask(label, ids, salt, start=1, prime=False):
        n = 16 if prime else 33 - start
        body = dict(model='/model', prompt=ids, temperature=0, max_tokens=n,
                    return_token_ids=True, cache_salt=f'native-{nonce}-{k}-{salt}')
        if not prime:
            body.update(logprobs=10, return_tokens_as_token_ids=True, ignore_eos=True)
        before = metrics()
        request = Request('http://127.0.0.1:18082/v1/completions', json.dumps(body).encode(),
                          {'Content-Type': 'application/json'})
        with urlopen(request, timeout=240) as response:
            reply = json.load(response)
        after = metrics()
        delta = {key: value - before.get(key, 0) for key, value in after.items()}
        answer = reply['choices'][0]
        tokens = answer['token_ids']
        out = dict(k=k, sample=idx, label=label, start=start, request=reply['id'], prompt=len(ids),
                   metrics=delta, ids=tokens)
        if not prime:
            assert len(tokens) == n
            stop = next((j for j, t in enumerate(tokens, start) if t != ref[j-1]), 32)
            out.update(last_comparable=stop, top=answer['logprobs']['top_logprobs'][:stop-start+1])
            if start == 1:
                out['retrieval'] = answer['text'].strip().startswith(x['key'])
        print(json.dumps(out), flush=True)
        assert delta['external_kv_transfer'] == 0
        assert delta['local_cache_hit'] + delta['local_compute'] == len(ids)
        if label.startswith('fresh') or prime:
            assert delta['local_cache_hit'] == 0
        return out

    # Preserve the original request boundaries, including the reference token
    # at step 11. Never compare positions beyond the first divergent prefix.
    if sys.argv[1:] == ['boundary']:
        hit = 61056 if k == 64 else 12672
        ask('prime_boundary', prompt[:hit], 'boundary', prime=True)
        start = 1 if k == 64 else 12
        result = ask('boundary', prompt + ref[:start-1], 'boundary', start)
        assert result['metrics']['local_cache_hit'] == hit
        return
    for trial in (1, 2):
        ask(f'fresh{trial}', prompt, trial)
    if k == 16:
        ask('retry12', prompt + ref[:11], 2, 12)
        ask('retry16', prompt + ref[:15], 2, 16)
        ask('fresh12', prompt + ref[:11], 'new', 12)
    ask('prime', x['prefix'], 'local', prime=True)
    if k == 64:
        ask('local', prompt, 'local')
    else:
        ask('local12', prompt + ref[:11], 'local', 12)


if __name__ == '__main__':
    nonce = time.time_ns()
    run(64, 24, nonce)
    run(16, 32, nonce)
