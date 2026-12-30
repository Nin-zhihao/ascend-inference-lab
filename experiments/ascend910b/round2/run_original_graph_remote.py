"""Original W8 TP1 MTP/ACL Graph diagnostic; preserves recovery and artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
from urllib.request import urlopen

from graph_launch import launch_plan
from run_demand_remote import rpc
from run_diagnostics_remote import CONTAINER, DOCKER, EVIDENCE, ROOT, healthy, host_script, run

VARIANTS = {'graph-mtp2': ('FULL_DECODE_ONLY', 2, False),
            'graph-mtp2-draft-eager': ('FULL_DECODE_ONLY', 2, True),
            'graph-mtp1': ('FULL_DECODE_ONLY', 1, False),
            'graph-no-mtp': ('FULL_DECODE_ONLY', 0, False),
            'eager-mtp2': ('NONE', 2, False),
            'eager-mtp1': ('NONE', 1, False),
            'eager-no-mtp': ('NONE', 0, False)}


def fetch(name):
    with urlopen(f'http://127.0.0.1:18081/{name}', timeout=20) as response:
        return response.read()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)


def launch(label, variant, cover_draft_decode):
    run(*DOCKER, 'start', CONTAINER)
    for relative in ('vllm_ascend/ascend_config.py', 'vllm_ascend/quantization/configs/modelslim_config.py'):
        source = ROOT / 'pristine' / relative.replace('/', '__')
        run(*DOCKER, 'cp', str(source), f'{CONTAINER}:/vllm-workspace/vllm-ascend/{relative}')
    launch = json.loads((EVIDENCE / 'e1-e1-kv-observed-launch.json').read_bytes())
    cmd = launch['command']
    for key in ('--max-num-seqs', '--max-num-batched-tokens', '--worker-extension-cls'):
        index = cmd.index(key)
        del cmd[index:index + 2]
    cmd.remove('--enforce-eager')
    mode, depth, draft_eager = VARIANTS[variant]
    plan = launch_plan(16, depth, 4096, mode, draft_eager, cover_draft_decode)
    cmd.extend(plan['argv'] + ['--worker-extension-cls', 'graph_observer.GraphObserver'])
    env = dict(launch['env'], PYTHONPATH='/experiment/round2/graph-smoke-src:/experiment')
    launch.update(phase=label, env=env, source_modified=False, MTP=bool(depth), graph_probe=plan)
    save(EVIDENCE / f'{label}-launch.json', launch)
    args = [*DOCKER, 'exec', '-d']
    for key, value in env.items():
        args += ['-e', f'{key}={value}']
    quoted = ' '.join(shlex.quote(arg) for arg in cmd)
    run(*args, CONTAINER, 'bash', '-lc', f'exec {quoted} > /experiment/evidence/{label}.log 2>&1')
    healthy()
    return launch


def collect(label, launch, all_sizes):
    coverage = range(1, 17) if all_sizes else (4, 8, 16)
    path = EVIDENCE / f'{label}-inputs.json'
    source = json.loads((EVIDENCE / 'e4-screen-inputs/mixed-domain.json').read_bytes())
    save(path, [row[:32] for row in source[:16]])
    freeze = EVIDENCE / f'{label}-freeze.json'
    save(freeze, dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), input_tokens=32,
                      engine_launch=launch, phase='original graph diagnostic, instrumented'))
    for n in coverage:
        prefix = f'{label}-c{n}'
        save(EVIDENCE / f'{prefix}-captured.json', rpc('begin_graph_trace'))
        try:
            run(*DOCKER, 'exec', CONTAINER, 'python3', '/experiment/benchmark.py',
                '--inputs', f'/experiment/evidence/{path.name}', '--freeze', f'/experiment/evidence/{freeze.name}',
                '--output', f'/experiment/evidence/{prefix}', '--concurrency', str(n), '--requests', str(n),
                '--output-tokens', '32')
        finally:
            save(EVIDENCE / f'{prefix}-graphs.json', rpc('end_graph_trace'))
            (EVIDENCE / f'{prefix}-metrics.txt').write_bytes(fetch('metrics'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant', choices=VARIANTS)
    p.add_argument('attempt', type=int)
    p.add_argument('--all-sizes', action='store_true')
    p.add_argument('--cover-draft-decode', action='store_true')
    args = p.parse_args()
    label = f'round2-b0-{args.variant}-{args.attempt}'
    if (EVIDENCE / f'{label}-launch.json').exists():
        p.error('attempt already exists')
    assert (Path(__file__).parent / 'graph_observer.py').is_file()
    host_script('window.py', 'preview')
    try:
        host_script('window.py', 'stop')
        launch_manifest = launch(label, args.variant, args.cover_draft_decode)
        collect(label, launch_manifest, args.all_sizes)
    finally:
        host_script('window.py', 'restore')
        host_script('production_verify_remote.py', 'restored', label)


if __name__ == '__main__':
    main()
