import ast
import json
import re
import subprocess
import uuid

from .prepare import ROOT, VERSIONS
from .audit import CPU, SOURCES, attribute, audit, namespace
from .scoring import score
from .compare import compare

IMAGE = 'sha256:3304b8b9aa57df890ccdf519795ec60d5317b1c1afbb985cf2e50d59cedc48ab'
LEGACY = ROOT.parent / 'arm-smoke'


def serve(gms):
    args = ('vllm serve /model --host 127.0.0.1 --port 18082 --served-model-name /model --tensor-parallel-size 1 '
            '--quantization ascend --max-model-len 135168 --max-num-seqs 8 --max-num-batched-tokens 4096 '
            '--enable-prefix-caching --mamba-cache-mode align --seed 42 --cudagraph-metrics '
            '--kv-cache-memory-bytes 15032385536 --shutdown-timeout 20').split()
    args += ['--speculative-config', json.dumps(dict(method='qwen3_5_mtp', num_speculative_tokens=2, enforce_eager=True)),
             '--compilation-config', json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY', cudagraph_capture_sizes=list(range(3,25,3))))]
    if gms:
        args += ['--kv-transfer-config', json.dumps(dict(kv_connector='AscendStoreConnector', kv_role='kv_both',
                 kv_load_failure_policy='fail', kv_connector_extra_config=dict(backend='mooncake', lookup_rpc_port='0', load_async=False)))]
    return args


def item(run, sample, role, attempt=0, mode='serial'):
    key = sample['sample_id']
    return dict(sample_id=key, prompt_token_ids=sample['prompt_token_ids'], generation_config=sample['generation_config'],
                role=role, mode=mode, attempt=attempt, salt=namespace(run, role, key, attempt, mode))


def collect(folder, name, groups, gms=False, memory=False):
    source = (ROOT / 'client.py').read_text(encoding='utf8')
    for module in ('native_focus', 'split_focus', 'offload_verify'):
        code = (LEGACY / (module + '.py')).read_text(encoding='utf8')
        for node in ast.parse(code).body:
            if isinstance(node, ast.FunctionDef) and node.name in ('post','metrics','reset_local','read_bytes','cool_buckets'):
                source += '\n' + ast.get_source_segment(code, node) + '\n'
    source += f'\nexecute({groups!r}, {gms}, {memory})\n'
    compile(source, 'client', 'exec')
    job = dict(**VERSIONS, cpu=CPU, gms=gms, nonce=uuid.uuid4().hex[:10], image=IMAGE, serve=serve(gms),
               installer=(LEGACY/'apply_align.py').read_text(encoding='utf8'), client=source,
               patch=(ROOT.parent/'patches/arm-gms-align.diff').read_text(encoding='utf8'))
    script = (ROOT/'host.py').read_text(encoding='utf8') + f'\nlaunch({job!r})\n'
    base = folder / 'logs' / name
    base.parent.mkdir(parents=True, exist_ok=True)
    with base.with_suffix('.jsonl').open('xb') as out, base.with_suffix('.log').open('xb') as err:
        subprocess.run(['ssh','-o','BatchMode=yes','arm-lab.invalid',f'taskset -c {CPU} python3 -Bu -'],
                       input=script.encode(), stdout=out, stderr=err, check=True)


def read_phase(folder, name, groups, samples, gms=False, memory=False):
    base = folder / 'logs' / name
    log = base.with_suffix('.log').read_text(encoding='utf8', errors='replace')
    host, service, *events = map(json.loads, base.with_suffix('.jsonl').read_bytes().splitlines())
    if host['cpuset'] != CPU or host['host_allowed'] != CPU or host['weights'] != VERSIONS['weights_revision']:
        raise ValueError('environment mismatch')
    if 'ACL graph replay is active' not in log or 'num_spec_tokens=2' not in log:
        raise ValueError('graph/MTP evidence missing')
    if gms and ('GMS_ALIGN_APPLIED' not in log or 'reset_prefix_cache?reset_external=false' not in log):
        raise ValueError('missing GMS patch')
    if gms:
        primed = [(e['prime']['sample_id'],e['prime']['cache_namespace']) for e in events if 'prime' in e]
        if primed != [(x['sample_id'],x['salt']) for group in groups for x in group]:
            raise ValueError('prime namespace mismatch')
    errors = {k: len(re.findall(pattern, log, re.I)) for k, pattern in {
        'load_errors': 'KV load failed|Failed to load blocks|SSD read failed|BUFFER_OVERFLOW|Failed to put',
        'mapping_errors': 'mapping (error|failed)|invalid block mapping',
        'cross_reads': 'cross.read error|cache key mismatch'}.items()}
    expected = [('memory', [x]) for group in groups for x in group] if memory else []
    expected.extend(('ssd' if gms else 'gm', group) for group in groups)
    batches = [e for e in events if 'rows' in e]
    sent = sum(len(e['rows']) for e in batches) + sum('prime' in e or 'pressure' in e for e in events)
    if log.count('POST /v1/completions HTTP/1.1" 200 OK') != sent or 'Traceback (most recent call last)' in log:
        raise ValueError('incomplete service log')
    result = []
    for index, ((path, group), batch) in enumerate(zip(expected, batches, strict=True)):
        a, b, rows = batch['before'], batch['after'], batch['rows']
        if len(group)>1 and batch.get('peak',0)<2:
            raise ValueError('concurrency not observed')
        if not a['io'] or a['io'].keys() != b['io'].keys():
            raise ValueError('engine changed')
        delta = {k:b['metrics'][k] - a['metrics'].get(k, 0) for k in SOURCES}
        verified = attribute(log, rows, delta)
        affinity = all(s['affinity'] and set(s['affinity'].values()) == {CPU} for s in (service,a,b))
        for item_spec, row in zip(group, rows, strict=True):
            key = item_spec['sample_id']
            if row['sample_id'] != key:
                raise ValueError('request order')
            sample = samples[key]
            row.update(**errors, path=batch['path'], batch_verified=verified, affinity_verified=affinity,
                       batch_id=f'{name}:{index}', io_scope='batch' if len(group)>1 else 'request',
                       peak_running=batch.get('peak') if len(group)>1 else None,
                       ssd_ops=b['ops']-a['ops'], ssd_read_bytes=sum(b['io'].values())-sum(a['io'].values()),
                       task=sample['task'], context_length=sample['context_length'], image=IMAGE,
                       service=service['service'], ascend=service['ascend'],
                       **{k:item_spec[k] for k in ('role','mode','attempt')})
            status, reason = audit(row, sample, path, item_spec['salt'])
            row.update(status=status, error=reason)
            if status == 'PASS':
                compare(row, row)
                row['score'] = score(sample, row['output_text'])
            result.append(row)
    if not result or len({r['request_id'] for r in result}) != len(result):
        raise ValueError('missing or duplicate requests')
    return result
