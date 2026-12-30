"""Run a same-checkpoint stock/offload PIECEWISE compatibility probe and restore production."""
import argparse
import json
from pathlib import Path
import subprocess
import traceback

from run_routing_tasks_remote import benchmark, launch
from run_w4_gate_remote import (CHECKPOINT, DOCKER, EVIDENCE, IMAGE, PROD, ROOT, SHARED, capture_log,
                                create, digest, info, install_candidate, read, ready, rpc, run, save, verify_prod)


def run_probe(container, dst, config):
    benchmark(container, dst, config, 4, 'warmup', 'mixed-domain', 8)
    for n in (1, 4, 8, 16):
        if config['slots'] is not None:
            assert rpc('reset_expert_cache_probe')['runtimes_cleared'] == 1
        save(dst / f'c{n}-captures.json', rpc('begin_piecewise_probe'))
        try:
            benchmark(container, dst, config, n, 'change-routing', 'mixed-domain', 8)
        finally:
            save(dst / f'c{n}-observed.json', rpc('end_piecewise_probe'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt', type=int)
    p.add_argument('production_id')
    p.add_argument('stable_screen_candidate', type=Path)
    p.add_argument('--only-stock', action='store_true')
    p.add_argument('--stock-reference', type=Path)
    args = p.parse_args()
    source = Path(__file__).resolve().parent
    screen = read(args.stable_screen_candidate)
    quant, slots = screen['quant'], screen['slots']
    if quant != 'w4' or slots is None:
        p.error('this probe expects the frozen W4 screen configuration')
    expected = read(args.stable_screen_candidate.parent / 'freeze.json')['selections']['w4']['candidate_sha256']
    assert digest(args.stable_screen_candidate) == expected
    old = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    before = verify_prod(old, args.production_id)
    assert before['health'] == 200
    assert not info(SHARED)['State']['Running'] and info(SHARED)['Image'] == IMAGE
    sealed = read(source / 'w4-output-v3-manifest.json')
    for field in ('shard_sha256', 'output_metadata_sha256'):
        assert all(digest(CHECKPOINT / name) == value for name, value in sealed[field].items())
    out = ROOT / 'round2' / f'piecewise-{args.attempt}'
    out.mkdir()
    save(out / 'production-before.json', before)
    save(out / 'eager-screen-config.json', screen)
    save(out / 'checkpoint.json', sealed)
    mount = '/experiment/' + source.relative_to(ROOT).as_posix()
    stages = ['stock'] if args.only_stock else ['stock', 'stock-eager', 'offload']
    if args.stock_reference:
        assert not args.only_stock
        reference = args.stock_reference.resolve(strict=True)
        assert reference.parent == out.parent and read(reference / 'checkpoint.json') == sealed
        assert read(reference / 'eager-screen-config.json') == screen
        assert read(reference / 'production-restored.json')['passed']
        for stage in ('stock', 'stock-eager'):
            assert read(reference / stage / 'status.json')['completed']
        save(out / 'stock-reference.json', {'source': reference.name})
        stages = ['offload']
    created = []
    try:
        for stage in stages:
            dest = out / stage
            dest.mkdir()
            container = f'strata-piecewise-{args.attempt}-{stage}'
            cfg = launch(quant, slots if stage == 'offload' else None, False, mount)
            cfg['env'].update(VLLM_USE_BREAKABLE_CUDAGRAPH='1', STRATA_PIECEWISE_DIAGNOSTIC='1')
            command = cfg['command']
            observer = command.index('--worker-extension-cls') + 1
            if stage == 'stock-eager':
                command[observer] = 'piecewise_observer.EagerRouteReference'
            else:
                command[observer] = 'piecewise_observer.PiecewiseObserver'
                command.remove('--enforce-eager')
                command += ['--compilation-config', json.dumps(dict(mode=0, cudagraph_mode='PIECEWISE',
                            cudagraph_capture_sizes=list(range(1, 17)), max_cudagraph_capture_size=16))]
            create(container, *command, env=cfg['env'])
            created.append((container, dest))
            if stage == 'offload':
                cfg['overlay_sha256'] = install_candidate(container, source)
            save(dest / 'launch.json', cfg)
        state = info(PROD)
        assert state['Id'] == args.production_id and state['State']['Running']
        run(*DOCKER, 'stop', '-t', '60', args.production_id)
        for container, dest in created:
            try:
                run(*DOCKER, 'start', container)
                ready(18081, 420, container)
                config = read(dest / 'launch.json')
                if dest.name == 'stock-eager':
                    assert rpc('begin_eager_route_reference')['layers'] == 40
                    try:
                        benchmark(container, dest, config, 1, 'change-routing', 'mixed-domain', 8)
                    finally:
                        save(dest / 'c1-ordered-routes.json', rpc('end_eager_route_reference'))
                else:
                    run_probe(container, dest, config)
                save(dest / 'status.json', {'completed': True})
            except Exception:
                save(dest / 'status.json', {'completed': False, 'error': traceback.format_exc()})
                raise
            finally:
                if info(container)['State']['Running']:
                    run(*DOCKER, 'stop', '-t', '25', container)
                capture_log(container, dest / 'engine.log')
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
