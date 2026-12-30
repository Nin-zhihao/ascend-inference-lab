"""Container probe. The launcher includes arm-smoke's HTTP and counter helpers."""
from concurrent.futures import ThreadPoolExecutor, wait
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def affinities():
    result = {}
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            fields = dict(line.split(':', 1) for line in p.read_text().splitlines() if ':' in line)
            result[p.parent.name + ':' + fields['Name'].strip()] = fields['Cpus_allowed_list'].strip()
        except (FileNotFoundError, ProcessLookupError):
            continue
    return result


def ask(item, prime=False):
    prompt = item['prompt_token_ids']
    body = dict(model='/model', prompt=prompt, cache_salt=item['salt'], **item['generation_config'])
    if prime:
        body.update(max_tokens=1, prompt=prompt[:-16])
    else:
        body.update(return_token_ids=True, logprobs=10, return_tokens_as_token_ids=True)
    begin = time.time()
    reply = post('v1/completions', **body)
    choice = reply['choices'][0]
    return dict(sample_id=item['sample_id'], cache_namespace=item['salt'], request_id=reply['id'],
                prompt_tokens=reply['usage']['prompt_tokens'], begin=begin, elapsed_seconds=time.time()-begin,
                output_text=choice['text'], output_token_ids=choice.get('token_ids'),
                top_k=(choice.get('logprobs') or {}).get('top_logprobs'), finish_reason=choice['finish_reason'])


def snapshot(gms):
    counts = metrics()
    io = {k: v for k, v in read_bytes().items() if 'EngineCor' in k}
    log = Path('/tmp/service.log').read_text(errors='replace')
    ops = re.findall(r'SSD Read: .*?, ops=(\d+)', log)
    if not io or (gms and not ops):
        raise RuntimeError('missing engine or Mooncake metrics')
    return dict(metrics=counts, io=io, ops=max(map(int, ops), default=0), affinity=affinities())


def measure(group, path):
    gms = path != 'gm'
    if gms:
        reset_local()
        if path == 'ssd' and not cool_buckets()['files']:
            raise RuntimeError('no SSD buckets')
        time.sleep(4)
    before = snapshot(gms)
    peak = 0
    with ThreadPoolExecutor(len(group)) as pool:
        jobs = [pool.submit(ask, x) for x in group]
        while len(group) > 1 and wait(jobs, timeout=.2).not_done:
            with urlopen('http://127.0.0.1:18082/metrics', timeout=10) as response:
                counts = re.findall(r'^vllm:num_requests_running\{[^}]*\} (\S+)', response.read().decode(), re.M)
            peak = max(peak, sum(map(float, counts)))
        rows = [job.result() for job in jobs]
    if gms:
        time.sleep(5)
    print(json.dumps(dict(rows=rows, path=path, peak=peak, before=before, after=snapshot(gms))), flush=True)


def execute(groups, gms, memory):
    print(json.dumps(dict(service=version('vllm'), ascend=version('vllm-ascend'), affinity=affinities())), flush=True)
    if not gms:
        for group in groups:
            measure(group, 'gm')
        return
    for group in groups:
        for item in group:
            print(json.dumps(dict(prime=ask(item, True))), flush=True)
            if memory:
                time.sleep(3)
                measure([item], 'memory')
    # Displace even the last target using unrelated namespaces and long inputs.
    ids = max((x['prompt_token_ids'] for group in groups for x in group), key=len)
    for i in range(7):
        reply = post('v1/completions', model='/model', prompt=(ids * 5)[:65000], max_tokens=1,
                     temperature=0, seed=42, cache_salt=groups[0][0]['salt'] + ':pressure:' + str(i))
        print(json.dumps(dict(pressure=reply['id'])), flush=True)
    time.sleep(12)
    for group in groups:
        measure(group, 'ssd')
