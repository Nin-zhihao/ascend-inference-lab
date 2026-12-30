"""Stock W4A8/W8A8 native MTP and ACL Graph matrix on the fixed 910B image."""
import argparse
from pathlib import Path
import subprocess

from audit_w4_checkpoint import digest
from graph_launch import launch_plan
from run_w4_gate_remote import (
    CHECKPOINT, DOCKER, EVIDENCE, IMAGE, PROD, ROOT, SHARED,
    capture_log, create, http, info, read, ready, rpc, run, save, verify_prod,
)

MODES = {
    'graph-mtp2': ('FULL_DECODE_ONLY', 2),
    'graph-mtp1': ('FULL_DECODE_ONLY', 1),
    'graph-no-mtp': ('FULL_DECODE_ONLY', 0),
    'eager-mtp2': ('NONE', 2),
    'eager-mtp1': ('NONE', 1),
    'eager-no-mtp': ('NONE', 0),
}


def configure(n, mode, depth, quant):
    template = read(EVIDENCE / 'e1-e1-kv-observed-launch.json')
    cmd = list(template['command'])
    if quant == 'w4':
        cmd[cmd.index('/models/35b')] = '/models/35b-w4'
    for key in ('--max-num-seqs', '--max-num-batched-tokens', '--worker-extension-cls'):
        idx = cmd.index(key)
        del cmd[idx:idx + 2]
    cmd.remove('--enforce-eager')
    plan = launch_plan(n, depth, 4096, mode, cover_draft_decode=bool(depth and mode != 'NONE'))
    cmd.extend(plan['argv'] + ['--worker-extension-cls', 'graph_observer.GraphObserver'])
    return cmd, template['env'], plan


def collect(container, out, launch, inputs):
    new = Path('/experiment') / out.relative_to(ROOT)
    freeze = dict(engine_launch=launch, input_tokens=1024, input_sha256=digest(inputs),
                  phase='stock W4 graph compatibility; instrumented short cell')
    save(out / 'freeze.json', freeze)
    args = [*DOCKER, 'exec', container, 'python', '/experiment/benchmark.py',
            '--inputs', str(Path('/experiment') / inputs.relative_to(ROOT)), '--freeze', str(new / 'freeze.json'),
            '--output-tokens', '32']
    run(*args, '--output', str(new / 'warmup'), '--concurrency', '4', '--requests', '4', timeout=180)
    for n in (4, 8, 16):
        label = f'c{n}'
        save(out / (label + '-captures.json'), rpc('begin_graph_trace'))
        try:
            result, metrics = http(18081, 'metrics')
            assert result == 200
            (out / (label + '-metrics-before.txt')).write_bytes(metrics)
            run(*args, '--output', str(new / label), '--concurrency', str(n), '--requests', str(n), timeout=180)
            result, metrics = http(18081, 'metrics')
            assert result == 200
            (out / (label + '-metrics-after.txt')).write_bytes(metrics)
        finally:
            save(out / (label + '-dispatch.json'), rpc('end_graph_trace'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=int)
    parser.add_argument('production_id')
    parser.add_argument('--quant', choices=('w4', 'w8'), default='w4')
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error('each mode must be unique')
    source = Path(__file__).resolve().parent
    arg_root = Path('/experiment') / source.relative_to(ROOT)
    previous = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    before = verify_prod(previous, args.production_id)
    assert not info(SHARED)['State']['Running'] and info(SHARED)['Image'] == IMAGE
    if args.quant == 'w4':
        manifest = read(source / 'w4-output-v3-manifest.json')
        for field in ('shard_sha256', 'output_metadata_sha256'):
            assert all(digest(CHECKPOINT / name) == expected for name, expected in manifest[field].items())
    else:
        manifest = read(source / 'baseline-manifest.json')['frozen_checkpoint_files']
        w8 = next(Path(m['Source']) for m in info(SHARED)['Mounts'] if m['Destination'] == '/models/35b')
        assert all(digest(w8 / name) == item['sha256'] for name, item in manifest.items())
    assert all((source / name).exists() for name in ('graph_observer.py', 'graph_launch.py'))
    out = ROOT / 'round2' / f'{args.quant}-stock-modes-{args.attempt}'
    out.mkdir()
    save(out / 'production-before.json', before)
    save(out / 'checkpoint.json', manifest)
    inputs = EVIDENCE / 'e4-screen-inputs/mixed-domain.json'
    names = {mode: f'strata-{args.quant}-{args.attempt}-{mode}' for mode in args.modes}
    for name in names.values():
        assert subprocess.run([*DOCKER, 'inspect', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0
    created = []
    try:
        now = info(PROD)
        assert now['Id'] == args.production_id and now['State']['Running']
        run(*DOCKER, 'stop', '-t', '60', args.production_id)
        for name in args.modes:
            container = names[name]
            dst = out / name
            dst.mkdir()
            command, env, graph = configure(16, *MODES[name], args.quant)
            env = dict(env, PYTHONPATH=str(arg_root) + ':/experiment')
            launch = dict(command=command, env=env, graph=graph, image=IMAGE, offload=False, mode=name, quant=args.quant)
            save(dst / 'launch.json', launch)
            try:
                create(container, *command, env=env)
                created.append(container)
                run(*DOCKER, 'start', container)
                ready(18081, 420, container)
                collect(container, dst, launch, inputs)
                save(dst / 'status.json', dict(status='COMPLETED', coverage_review_required=True))
            except Exception as exc:
                save(dst / 'status.json', dict(status='FAIL', error=str(exc), error_type=type(exc).__name__))
            finally:
                if container in created:
                    subprocess.run([*DOCKER, 'stop', '-t', '25', container], check=False)
                    assert not info(container)['State']['Running']
                    capture_log(container, dst / 'engine.log')
    finally:
        try:
            for container in created:
                if info(container)['State']['Running']:
                    run(*DOCKER, 'stop', '-t', '25', container)
        finally:
            if not info(args.production_id)['State']['Running']:
                run(*DOCKER, 'start', args.production_id)
            ready(18080, 520)
            save(out / 'production-restored.json', verify_prod(previous, args.production_id, restored=True))


if __name__ == '__main__':
    main()
