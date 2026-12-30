"""Run the W8 exact demand experiment and restore the original service."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import traceback
from urllib.request import Request, urlopen

from run_diagnostics_remote import CONTAINER, DOCKER, EVIDENCE, ROOT, healthy, host_script, run

SRC = ROOT / 'round2/demand-01-src'
OUT = ROOT / 'round2/demand-03'
PHASES = (('e3-candidate-215', 'demand'), ('e3-candidate-216', 'full'))


def rpc(method, **kwargs):
    request = Request('http://127.0.0.1:18081/collective_rpc',
                      data=json.dumps({'method': method, 'kwargs': kwargs}).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=70) as result:
        return json.load(result)['results'][0]


def launch(phase, mode, source_dir=SRC):
    run(*DOCKER, 'start', CONTAINER)
    hashes = {}
    for name in ('config.py', 'binding.py', 'storage.py', 'fallback.py', 'prefetch.py', 'slots.py', 'schemes.py'):
        source = source_dir / name
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        run(*DOCKER, 'cp', str(source), f'{CONTAINER}:/vllm-workspace/vllm-ascend/vllm_ascend/expert_offload/{name}')
    for relative in ('ascend_config.py', 'quantization/configs/modelslim_config.py'):
        source = ROOT / 'candidate/vllm_ascend' / relative
        hashes[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
        run(*DOCKER, 'cp', str(source), f'{CONTAINER}:/vllm-workspace/vllm-ascend/vllm_ascend/{relative}')
    manifest = json.loads((EVIDENCE / 'e1-e1-kv-observed-launch.json').read_bytes())
    cmd = manifest['command']
    cmd[cmd.index('--worker-extension-cls') + 1] = 'route_observer.RouteObserver'
    index = cmd.index('--additional-config') + 1
    extra = json.loads(cmd[index])
    extra['routed_expert_offload'] = dict(enabled=True, slots=128, policy='cache', fallback_mode=mode)
    cmd[index] = json.dumps(extra)
    manifest.update(phase=phase, file_sha256=hashes, source_modified=True)
    observer_path = source_dir / 'route_observer.py'
    hashes['route_observer.py'] = hashlib.sha256(observer_path.read_bytes()).hexdigest()
    container_source = '/experiment/' + source_dir.relative_to(ROOT).as_posix()
    env = dict(manifest['env'], PYTHONPATH=container_source + ':/experiment')
    manifest['env'] = env
    with (EVIDENCE / f'{phase}-launch.json').open('x') as output:
        json.dump(manifest, output, indent=2)
    args = [*DOCKER, 'exec', '-d']
    for key, value in env.items():
        args += ['-e', f'{key}={value}']
    quoted = ' '.join(shlex.quote(arg) for arg in cmd)
    run(*args, CONTAINER, 'bash', '-lc', f'exec {quoted} > /experiment/evidence/{phase}.log 2>&1')
    healthy()
    return manifest


def route_cells(phase, manifest):
    corpus = json.loads((EVIDENCE / 'e4-screen-inputs/manifest.json').read_bytes())
    for concurrency in (1, 4, 8, 16):
        for domain in ('same-domain', 'mixed-domain'):
            for temperature in ('cold', 'hot'):
                if temperature == 'cold':
                    assert rpc('reset_expert_cache_probe') == {'runtimes_cleared': 1}
                label = f'{phase}-route-c{concurrency}-{domain}-{temperature}'
                freeze = EVIDENCE / f'{label}-freeze.json'
                freeze.write_text(json.dumps(dict(engine_launch=manifest, input_tokens=1024,
                                                  input_sha256=corpus['files'][domain]['sha256'],
                                                  phase='route trace only')))
                receipt = rpc('begin_route_trace', label=label)
                if receipt != {'route_trace_armed': label}:
                    raise RuntimeError(f'route trace RPC returned {receipt!r}')
                try:
                    run(*DOCKER, 'exec', CONTAINER, 'python3', '/experiment/benchmark.py',
                        '--inputs', f'/experiment/evidence/e4-screen-inputs/{domain}.json',
                        '--freeze', f'/experiment/evidence/{freeze.name}',
                        '--output', f'/experiment/evidence/{label}', '--concurrency', str(concurrency),
                        '--requests', str(concurrency), '--output-tokens', '8')
                finally:
                    assert rpc('end_route_trace') == {'route_trace_closed': True}


def layer_probe(phase, reference=None, out=OUT):
    name = 'round2-' + phase.rsplit('-', 1)[-1]
    steps = 8
    forced_ids = None
    if reference is not None:
        raw = subprocess.check_output(['sudo', '-n', 'cat',
                                       str(EVIDENCE / ('e3-logits-' + reference) / 'observed.json')])
        forced_ids = json.loads(raw)['argmax']
    rpc('arm_logit_probe', name=name, forced_ids=forced_ids, steps=steps, layer_trace=True, reference=reference)
    tokens = json.loads((EVIDENCE / 'e1-paired-inputs.json').read_bytes())[4]
    body = dict(model='strata-baseline-35b', prompt=tokens, temperature=0, max_tokens=steps,
                ignore_eos=True, stream=False)
    request = Request('http://127.0.0.1:18081/v1/completions', data=json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    assert result['usage']['completion_tokens'] == steps
    (out / f'{name}-response.json').write_text(json.dumps(result))
    return name


def main():
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coalesced', action='store_true', help='pair short C8 coalesced vs exact demand')
    args = parser.parse_args()
    out, source_dir, phases = OUT, SRC, PHASES
    if args.coalesced:
        out = ROOT / 'round2/demand-04'
        source_dir = ROOT / 'round2/demand-04-src'
        phases = (('e3-candidate-217', 'demand_small_coalesced'), ('e3-candidate-218', 'demand'))
    host_script('window.py', 'preview')
    assert json.loads((EVIDENCE / 'e4-screen-inputs/manifest.json').read_bytes())['files']
    for phase, _ in phases:
        assert not (EVIDENCE / f'{phase}-launch.json').exists()
    for filename in ('binding.py', 'config.py', 'fallback.py', 'storage.py', 'route_observer.py', 'slots.py', 'prefetch.py', 'schemes.py'):
        assert (source_dir / filename).is_file(), f'missing {filename} in the frozen overlay'
    out.mkdir(parents=True)
    try:
        host_script('window.py', 'stop')
        if not args.coalesced:
            run(*DOCKER, 'start', CONTAINER)
            with (out / 'overlap.jsonl').open('wb') as data, (out / 'overlap.stderr').open('wb') as errors:
                try:
                    probe = subprocess.run([*DOCKER, 'exec', CONTAINER, 'python3',
                                            '/experiment/round2/demand-01-src/overlap_probe.py',
                                            '--trace', '/experiment/round2/demand-03/overlap-trace'],
                                           stdout=data, stderr=errors, timeout=90)
                    (out / 'overlap-status.txt').write_text(str(probe.returncode))
                except subprocess.TimeoutExpired:
                    (out / 'overlap-status.txt').write_text('timeout')
            run(*DOCKER, 'stop', '-t', '15', CONTAINER)
        probe_reference = None
        for phase, mode in phases:
            print('Launching', phase, mode, flush=True)
            manifest = launch(phase, mode, source_dir)
            host_script('run_screen_cell_remote.py', phase, 'diagnostic')
            probe_reference = layer_probe(phase, probe_reference, out)
            if mode == 'demand' and not args.coalesced:
                route_cells(phase, manifest)
            run(*DOCKER, 'stop', '-t', '15', CONTAINER)
    except BaseException:
        (out / 'runner-failure.txt').write_text(datetime.now(timezone.utc).isoformat() + '\n' + traceback.format_exc())
        raise
    finally:
        host_script('window.py', 'restore')
        host_script('production_verify_remote.py', 'restored', 'round2-' + out.name)


if __name__ == '__main__':
    main()
