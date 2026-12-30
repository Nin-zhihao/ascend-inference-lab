"""Read-only production recheck, then a stock isolated 910B W4A8 gate."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
from urllib.request import Request, urlopen

from audit_w4_checkpoint import digest


ROOT = Path('/home/armuser/strata-910b-poc-20261116')
CHECKPOINT = Path('/home/armuser/workspace/quantization/qwen36-35b-w4a8-20261118/output-v3')
IMAGE = 'sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db'
SHARED = 'strata-910b-e0-20261116'
PROD = 'qwen38-27b-vllm'
DOCKER = ('sudo', '-n', 'docker')
EVIDENCE = ROOT / 'evidence'
MODEL = 'qwen3.8-27b-w8a8'


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def info(named):
    return json.loads(subprocess.check_output([*DOCKER, 'inspect', named]))[0]


def http(port, path, body=None, timeout=10):
    req = Request(f'http://127.0.0.1:{port}/{path}', data=None if body is None else json.dumps(body).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def verify_prod(previous, approved_id, *, restored=False):
    device = info(PROD)
    assert device['State']['Running'] and device['Id'] == approved_id
    model_mount = next(m for m in device['Mounts'] if m['Destination'] == '/models/qwen38-27b-w8a8')
    model = Path(model_mount['Source'])
    expected = dict(previous, id=approved_id)
    status = dict(id=device['Id'], image_id=device['Image'], entrypoint=device['Config']['Entrypoint'],
                  cmd=device['Config']['Cmd'], model_mount=model_mount,
                  unit_sha256=hashlib.sha256(subprocess.check_output(
                      ['sudo', '-n', 'systemctl', 'cat', 'qwen38-vllm'])).hexdigest(),
                  script_sha256={p: digest(Path(p)) for p in previous['script_sha256']},
                  model_sha256={p.name: digest(p) for p in model.iterdir()
                                if p.is_file() and p.suffix in ('.json', '.safetensors')})
    assert status == expected, [k for k in status if status[k] != expected[k]]
    code, body = http(18080, 'v1/models')
    assert code == 200 and MODEL in [m['id'] for m in json.loads(body)['data']]
    payload = dict(model=MODEL, prompt='Complete this arithmetic expression: 2 + 2 =',
                   max_tokens=8, ignore_eos=True, temperature=0, seed=42, stream=False)
    code, body = http(18080, 'v1/completions', payload, 120)
    resp = json.loads(body)
    assert code == 200 and resp['usage']['completion_tokens'] == 8 and resp['choices'][0]['text'].strip()
    return dict(utc=datetime.now(timezone.utc).isoformat(), historical_id=previous['id'], status=status,
                health=http(18080, 'health')[0], request_http=code, response=resp, restored=restored, passed=True)


def ready(port, seconds, container=None):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        if container is not None and not info(container)['State']['Running']:
            raise RuntimeError('isolated serving process exited; inspect container log')
        try:
            if http(port, 'health', timeout=3)[0] == 200:
                return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError(f'health timeout on {port}')


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def create(container, *command, env=None):
    args = [*DOCKER, 'create', '--restart=no', '--name', container,
            '--network', 'host', '--shm-size=8g', '--ulimit', 'memlock=-1:-1',
            '--volumes-from', SHARED, '--mount', f'type=bind,source={CHECKPOINT},target=/models/35b-w4,readonly',
            '--entrypoint', '/bin/bash']
    for d in ('davinci3', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args += ['--device', '/dev/' + d]
    for k, v in (env or {}).items():
        args += ['--env', f'{k}={v}']
    shell = 'exec ' + ' '.join(shlex.quote(c) for c in command)
    run(*args, IMAGE, '-lc', shell)
    assert info(container)['Image'] == IMAGE


def capture_log(container, path):
    with path.open('xb') as log:
        subprocess.run([*DOCKER, 'logs', container], stdout=log, stderr=subprocess.STDOUT, check=False)


def native_probe(out, container, arg_root, candidate_store=False, failure_probe=False,
                 copy_probe=False, ready_cold_probe=False):
    run(*DOCKER, 'start', container)
    try:
        log = out / 'native.log'
        with log.open('xb') as stream:
            extra = ('--candidate-store',) if candidate_store else ()
            if failure_probe:
                extra += ('--failure-probe',)
            if copy_probe:
                extra += ('--copy-probe',)
            if ready_cold_probe:
                extra += ('--ready-cold-probe',)
            run(*DOCKER, 'exec', container, 'python', str(arg_root / 'w4_native_probe.py'),
                '/models/35b-w4', str(Path('/experiment') / out.relative_to(ROOT) / 'native.json'), *extra,
                stdout=stream, stderr=subprocess.STDOUT, timeout=240 if ready_cold_probe else 180)
        raw = subprocess.check_output(['sudo', '-n', 'cat', str(out / 'native.json')])
        assert json.loads(raw)['passed']
    finally:
        run(*DOCKER, 'stop', '-t', '15', container)


def install_candidate(container, source):
    target = '/vllm-workspace/vllm-ascend/vllm_ascend'
    files = {'ascend_config.py': 'ascend_config.py', 'modelslim_config.py': 'quantization/configs/modelslim_config.py'}
    directory = source / 'expert_offload'
    expected = ('binding.py', 'config.py', 'fallback.py', 'storage.py', 'slots.py', 'prefetch.py', 'schemes.py')
    assert sorted(p.name for p in directory.iterdir()) == sorted(expected)
    run(*DOCKER, 'cp', str(directory), f'{container}:{target}/')
    for name, dest in files.items():
        run(*DOCKER, 'cp', str(source / name), f'{container}:{target}/{dest}')
    return {name: digest(source / name) for name in (*files, *('expert_offload/' + n for n in expected))}


def rpc(method, **kwargs):
    _, data = http(18081, 'collective_rpc', dict(method=method, kwargs=kwargs), 90)
    return json.loads(data)['results'][0]


def teacher_probe(out, label, ref=None, *, routing=False):
    label = out.parent.name + '-' + out.name + '-' + label
    steps = 8
    src = None
    if ref:
        path = EVIDENCE / ('e3-logits-' + ref) / 'observed.json'
        src = json.loads(subprocess.check_output(['sudo', '-n', 'cat', str(path)]))['argmax']
    rpc('arm_logit_probe', name=label, forced_ids=src, steps=steps, reference=ref, layer_trace=True)
    tokens = read(EVIDENCE / 'e1-paired-inputs.json')[4]
    if routing:
        assert rpc('begin_w4_routing')['armed'] == 40
    try:
        _, data = http(18081, 'v1/completions', dict(model='strata-baseline-35b', prompt=tokens, temperature=0,
                       max_tokens=steps, ignore_eos=True, stream=False), 220)
    finally:
        if routing:
            save(out / 'ordered-routes.json', rpc('end_w4_routing'))
    assert json.loads(data)['usage']['completion_tokens'] == steps
    result = EVIDENCE / ('e3-logits-' + label) / 'observed.json'
    observed = json.loads(subprocess.check_output(['sudo', '-n', 'cat', str(result)]))
    save(out / (label + '-teacher.json'), observed)
    return label


def serve(out, container, arg_root, *, candidate=False, teacher=False, reference=None, routing=False):
    template = read(EVIDENCE / 'e1-e1-kv-observed-launch.json')
    cmd = template['command']
    cmd[cmd.index('/models/35b')] = '/models/35b-w4'
    cmd[cmd.index('--worker-extension-cls') + 1] = ('route_observer.RouteObserver' if candidate
                                                  else 'w4_native_observer.W4NativeObserver')
    if routing:
        cmd[cmd.index('--worker-extension-cls') + 1] = 'w4_g0_observer.W4G0Observer'
    if candidate:
        index = cmd.index('--additional-config') + 1
        config = json.loads(cmd[index])
        config['routed_expert_offload'] = dict(enabled=True, expert_scheme='W4A8_DYNAMIC', slots=96,
                                              policy='cache', fallback_mode='demand')
        cmd[index] = json.dumps(config)
    env = dict(template['env'], PYTHONPATH=str(arg_root) + ':/experiment')
    create(container, *cmd, env=env)
    files = install_candidate(container, ROOT / arg_root.relative_to('/experiment')) if candidate else {}
    save(out / 'launch.json', dict(command=cmd, env=env, image=IMAGE, mount=str(CHECKPOINT),
                                  enforce_eager=True, mtp=False, offload=candidate, sha256=files))
    run(*DOCKER, 'start', container)
    ready(18081, 390, container)
    if candidate:
        record = dict(kv=rpc('describe_frozen_kv'), offload=rpc('describe_routed_offload'))
        assert len(record['offload']['layers']) == 40
    else:
        record = rpc('describe_w4_baseline')
        assert record['w4_layers'] == 40 and record['npu_weight_storage_bytes'] > 0
    save(out / 'actual-weights-kv.json', record)
    def cell(n, domain, suffix=''):
        corpus = EVIDENCE / 'e4-screen-inputs' / (domain + '.json')
        label = f'c{n}-{domain}' + suffix
        dest = Path('/experiment') / out.relative_to(ROOT)
        save(out / (label + '-freeze.json'), dict(engine_launch=read(out / 'launch.json'), input_tokens=1024,
                                                  input_sha256=digest(corpus), phase='W4 diagnostic'))
        run(*DOCKER, 'exec', container, 'python', '/experiment/benchmark.py',
            '--inputs', str(Path('/experiment') / corpus.relative_to(ROOT)), '--freeze', str(dest / (label + '-freeze.json')),
            '--output', str(dest / label), '--concurrency', str(n), '--requests', str(n), '--output-tokens', '32', timeout=200)

    for n in (1, 8):
        for domain in ('same-domain', 'mixed-domain'):
            cell(n, domain)
    if candidate:
        save(out / 'candidate-traffic.json', rpc('describe_routed_offload'))
    label = teacher_probe(out, 'candidate' if candidate else 'b0', reference, routing=routing) if teacher else None
    if candidate and routing:
        assert rpc('begin_w4_timing')['armed']
        try:
            cell(8, 'mixed-domain', '-host-timing')
        finally:
            save(out / 'host-timing.json', rpc('end_w4_timing'))
    return label


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt', type=int)
    p.add_argument('production_id')
    p.add_argument('--preview-only', action='store_true')
    p.add_argument('--candidate', action='store_true')
    p.add_argument('--g0', action='store_true', help='route fingerprints, injected failures, separate host timing')
    p.add_argument('--copy-probe', action='store_true', help='run only candidate native store and copy lifecycle')
    p.add_argument('--ready-cold-probe', action='store_true', help='run only the candidate single-layer split panel')
    args = p.parse_args()
    if (args.g0 or args.copy_probe or args.ready_cold_probe) and not args.candidate:
        p.error('candidate probes require --candidate')
    if sum((args.g0, args.copy_probe, args.ready_cold_probe)) > 1:
        p.error('select one diagnostic window')
    native_only = args.copy_probe or args.ready_cold_probe
    source = Path(__file__).resolve().parent
    arg_root = Path('/experiment') / source.relative_to(ROOT)
    old = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    before = verify_prod(old, args.production_id)
    if args.preview_only:
        print(json.dumps(before))
        return
    assert not info(SHARED)['State']['Running'] and info(SHARED)['Image'] == IMAGE
    local_image = subprocess.check_output([*DOCKER, 'image', 'inspect', '-f', '{{.Id}}', IMAGE]).decode().strip()
    assert local_image == IMAGE
    manifest = read(source / 'w4-output-v3-manifest.json')
    assert not manifest['unexpected_changes'] and not manifest['missing_same_name']
    assert all(digest(CHECKPOINT / name) == sha for name, sha in manifest['shard_sha256'].items())
    assert all(digest(CHECKPOINT / name) == sha for name, sha in manifest['output_metadata_sha256'].items())
    label = f'w4-gate-{args.attempt}'
    out = ROOT / 'round2' / label
    out.mkdir()
    save(out / 'production-before.json', before)
    save(out / 'checkpoint.json', manifest)
    quality = read(source / 'w4-cross-quantization-quality.json')
    assert digest(EVIDENCE / 'g1-frozen.json') == quality['dataset_sha256']
    save(out / 'quality-contract.json', quality)
    exp = (f'strata-w4-op-{args.attempt}', f'strata-w4-b0-{args.attempt}')
    if args.candidate:
        assert read(ROOT / 'round2/w4-gate-232/production-restored.json')['passed']
        exp += (f'strata-w4-offload-{args.attempt}',)
        if not native_only:
            for suffix in ('stock-b0', 'offload-candidate'):
                assert not (EVIDENCE / f'e3-logits-{label}-{suffix}').exists()
    if native_only:
        exp = exp[:1]
    for name in exp:
        assert subprocess.run([*DOCKER, 'inspect', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0
    create(exp[0], 'sleep', 'infinity')  # Validate Docker flags and mounts before interrupting production.
    if args.candidate:
        save(out / 'candidate-overlay.json', install_candidate(exp[0], source))
    try:
        now = info(PROD)
        assert now['Id'] == args.production_id and now['State']['Running']
        run(*DOCKER, 'stop', '-t', '60', args.production_id)
        if native_only:
            native_probe(out, exp[0], arg_root, candidate_store=True,
                         copy_probe=args.copy_probe, ready_cold_probe=args.ready_cold_probe)
        elif args.candidate:
            native_probe(out, exp[0], arg_root, candidate_store=True, failure_probe=args.g0)
            control, candidate = out / 'stock', out / 'offload'
            control.mkdir()
            candidate.mkdir()
            label = serve(control, exp[1], arg_root, teacher=True, routing=args.g0)
            run(*DOCKER, 'stop', '-t', '25', exp[1])
            serve(candidate, exp[2], arg_root, candidate=True, teacher=True, reference=label, routing=args.g0)
        else:
            native_probe(out, exp[0], arg_root)
            serve(out, exp[1], arg_root)
    finally:
        try:
            for name in exp:
                item = subprocess.run([*DOCKER, 'inspect', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if item.returncode == 0:
                    subprocess.run([*DOCKER, 'stop', '-t', '25', name], check=False)
                    assert not info(name)['State']['Running']
                    capture_log(name, out / (name + '.log'))
        finally:
            if not info(args.production_id)['State']['Running']:
                run(*DOCKER, 'start', args.production_id)
            ready(18080, 520)
            save(out / 'production-restored.json', verify_prod(old, args.production_id, restored=True))
            print('production restored and verified', flush=True)


if __name__ == '__main__':
    main()
