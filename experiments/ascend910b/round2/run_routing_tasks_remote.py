"""Guarded W4/W8 router shadow and exact demand slot screening on 910B."""
import argparse
import json
from pathlib import Path
import subprocess
import traceback

from run_w4_gate_remote import (CHECKPOINT, DOCKER, EVIDENCE, IMAGE, PROD, ROOT, SHARED,
                                capture_log, create, digest, info, install_candidate, read, ready, rpc, run, save, verify_prod)


def launch(quant, slots, shadow, mount_source):
    template = read(EVIDENCE / 'e1-e1-kv-observed-launch.json')
    cmd = template['command']
    if quant == 'w4':
        cmd[2] = '/models/35b-w4'
    cmd[cmd.index('--max-num-seqs') + 1] = '16'
    observer = 'shadow_router_observer.ShadowRouterObserver' if shadow else 'route_observer.RouteObserver'
    if slots is None:
        observer = 'kv_observer.KVObserver'
    cmd[cmd.index('--worker-extension-cls') + 1] = observer
    if slots is not None:
        i = cmd.index('--additional-config') + 1
        extra = json.loads(cmd[i])
        extra['routed_expert_offload'] = dict(enabled=True, slots=slots, policy='cache', fallback_mode='demand',
                                              expert_scheme=f'{quant.upper()}A8_DYNAMIC')
        cmd[i] = json.dumps(extra)
    env = dict(template['env'], PYTHONPATH=mount_source + ':/experiment')
    return dict(command=cmd, env=env, image=IMAGE, quant=quant, slots=slots, shadow=shadow)


def benchmark(container, dst, config, n, temperature, domain, tokens):
    inputs = EVIDENCE / 'e4-screen-inputs' / (domain + '.json')
    to_container = lambda p: str(Path('/experiment') / p.relative_to(ROOT))
    phase = f'c{n}-{domain}-{temperature}'
    freeze = dst / f'{phase}-freeze.json'
    save(freeze, dict(engine_launch=config, input_tokens=1024, input_sha256=digest(inputs),
                      phase='router shadow' if config['shadow'] else 'slot screening'))
    run(*DOCKER, 'exec', container, 'python', '/experiment/benchmark.py', '--inputs', to_container(inputs),
        '--freeze', to_container(freeze), '--output', to_container(dst / phase), '--concurrency', str(n),
        '--requests', str(n), '--output-tokens', str(tokens), timeout=240)


def screen(container, dst, config):
    (dst / 'hbm-ready.txt').write_bytes(subprocess.check_output(['npu-smi', 'info']))
    if config['slots'] is not None:
        save(dst / 'allocation.json', rpc('describe_routed_offload'))
    else:
        save(dst / 'allocation.json', rpc('describe_frozen_kv'))
    benchmark(container, dst, config, 4, 'warmup', 'mixed-domain', 8)
    if config['slots'] is not None:
        save(dst / 'post-warmup-traffic.json', rpc('describe_routed_offload'))
    for n in (4, 8, 16):
        for temperature in ('cold', 'hot'):
            if temperature == 'cold' and config['slots'] is not None:
                assert rpc('reset_expert_cache_probe')['runtimes_cleared'] == 1
            benchmark(container, dst, config, n, temperature, 'mixed-domain', 32)
            if config['slots'] is not None:
                save(dst / f'c{n}-{temperature}-traffic.json', rpc('describe_routed_offload'))


def shadow(container, dst, config):
    save(dst / 'allocation.json', rpc('describe_routed_offload'))
    # Untimed shadow cells replay actual next-layer expert demand.
    for n in (4, 8, 16):
        assert rpc('reset_expert_cache_probe')['runtimes_cleared'] == 1
        save(dst / f'c{n}-armed.json', rpc('begin_shadow'))
        try:
            benchmark(container, dst, config, n, 'cold', 'mixed-domain', 8)
        finally:
            save(dst / f'c{n}-shadow.json', rpc('end_shadow'))
        save(dst / f'c{n}-traffic.json', rpc('describe_routed_offload'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('attempt', type=int)
    parser.add_argument('production_id')
    parser.add_argument('group', choices=('shadow', 'screen'))
    parser.add_argument('--only', nargs='+')
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    old = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    before = verify_prod(old, args.production_id)
    assert before['health'] == 200
    assert not info(SHARED)['State']['Running'] and info(SHARED)['Image'] == IMAGE
    manifest = read(source / 'w4-output-v3-manifest.json')
    for field in ('shard_sha256', 'output_metadata_sha256'):
        assert all(digest(CHECKPOINT / name) == value for name, value in manifest[field].items())
    matrix = ([('w4', 96), ('w8', 128)] if args.group == 'shadow' else
              [('w4', n) for n in (None, 64, 96, 112, 128, 192)] + [('w8', n) for n in (None, 64, 128, 192)])
    variants = {f'{q}-{n or "stock"}': (q, n) for q, n in matrix}
    selected = args.only or list(variants)
    if len(set(selected)) != len(selected) or not set(selected) <= variants.keys():
        parser.error(f'expected unique variant names from {list(variants)}')
    if any(variants[label][0] == 'w8' for label in selected):
        w8 = next(Path(m['Source']) for m in info(SHARED)['Mounts'] if m['Destination'] == '/models/35b')
        files = read(source / 'baseline-manifest.json')['frozen_checkpoint_files']
        assert all(digest(w8 / name) == desc['sha256'] for name, desc in files.items())
    out = ROOT / 'round2' / f'{args.group}-{args.attempt}'
    out.mkdir()
    save(out / 'production-before.json', before)
    save(out / 'checkpoints.json', {'w4': manifest, 'w8': files if any(variants[label][0] == 'w8' for label in selected) else None})
    containers = {label: f'strata-{args.group}-{args.attempt}-{label}' for label in selected}
    created = []
    mount = '/experiment/' + source.relative_to(ROOT).as_posix()
    try:
        for label in selected:
            quant, slots = variants[label]
            container = containers[label]
            dst = out / label
            dst.mkdir()
            cfg = launch(quant, slots, args.group == 'shadow', mount)
            create(container, *cfg['command'], env=cfg['env'])
            created.append((container, dst))
            if slots is not None:
                cfg['overlay_sha256'] = install_candidate(container, source)
            save(dst / 'launch.json', cfg)
        now = info(PROD)
        assert now['Id'] == args.production_id and now['State']['Running']
        run(*DOCKER, 'stop', '-t', '60', args.production_id)
        for container, dst in created:
            print('Testing', dst.name, flush=True)
            try:
                run(*DOCKER, 'start', container)
                ready(18081, 480, container)
                (shadow if args.group == 'shadow' else screen)(container, dst, read(dst / 'launch.json'))
                save(dst / 'status.json', {'passed': True})
            except Exception:
                save(dst / 'status.json', {'passed': False, 'error': traceback.format_exc()})
                if args.group != 'screen':
                    raise
            finally:
                if info(container)['State']['Running']:
                    run(*DOCKER, 'stop', '-t', '25', container)
                capture_log(container, dst / 'engine.log')
    finally:
        try:
            for container, _ in created:
                if info(container)['State']['Running']:
                    run(*DOCKER, 'stop', '-t', '25', container)
        finally:
            if not info(args.production_id)['State']['Running']:
                run(*DOCKER, 'start', args.production_id)
            ready(18080, 520)
            save(out / 'production-restored.json', verify_prod(old, args.production_id, restored=True))


if __name__ == '__main__':
    main()
