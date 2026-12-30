"""Run stock vs isolated candidate eager MTP, retaining actual rollback observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
import traceback

from graph_launch import launch_plan
from run_routing_tasks_remote import benchmark, launch
from run_w4_gate_remote import (CHECKPOINT, DOCKER, EVIDENCE, IMAGE, PROD, ROOT, SHARED, capture_log,
                                create, digest, http, info, install_candidate, read, ready, rpc, run, save, verify_prod)


def request(ids, seq):
    payload = dict(model='strata-baseline-35b', prompt=ids, temperature=0, seed=42, max_tokens=32,
                   ignore_eos=True, stream=False, return_token_ids=True)
    status, response = http(18081, 'v1/completions', payload, timeout=240)
    result = json.loads(response)
    assert status == 200 and result['usage']['completion_tokens'] == 32
    return dict(seq=seq, response=result, input_tokens=len(ids))


def observe(dst, config, container):
    benchmark(container, dst, config, 4, 'warmup', 'mixed-domain', 8)
    src = read(EVIDENCE / 'e4-screen-inputs/mixed-domain.json')
    for case in ('paired', 'mixed'):
        save(dst / f'{case}-config.json', rpc('begin_mtp_probe', capture_routes=True))
        for key in ('metrics-before', 'requests', 'metrics-after', 'observed'):
            assert not (dst / f'{case}-{key}.json').exists()
        try:
            (dst / f'{case}-metrics-before.txt').write_bytes(http(18081, 'metrics')[1])
            if case == 'paired':
                results = [request(src[i][:128], i) for i in range(3)]
            else:
                with ThreadPoolExecutor(4) as workers:
                    pending = [workers.submit(request, src[0][:64], 0)]
                    time.sleep(.15)
                    pending.extend(workers.submit(request, ids, i) for i, ids in enumerate(
                        (src[1] * 8, src[2][:64], src[3]), 1))
                    results = [job.result() for job in pending]
            save(dst / f'{case}-requests.json', results)
            (dst / f'{case}-metrics-after.txt').write_bytes(http(18081, 'metrics')[1])
        finally:
            save(dst / f'{case}-observed.json', rpc('end_mtp_probe'))
    for n in (4, 8, 16):
        benchmark(container, dst, config, n, 'untimed-observer-off', 'mixed-domain', 32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt', type=int)
    p.add_argument('production_id')
    p.add_argument('candidate', type=Path)
    p.add_argument('--depth', type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    source = Path(__file__).resolve().parent
    screen = read(args.candidate)
    assert screen['quant'] == 'w4' and screen['slots'] is not None
    assert digest(args.candidate) == read(args.candidate.parent / 'freeze.json')['selections']['w4']['candidate_sha256']
    old = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    before = verify_prod(old, args.production_id)
    assert not info(SHARED)['State']['Running'] and info(SHARED)['Image'] == IMAGE
    sealed = read(source / 'w4-output-v3-manifest.json')
    for group in ('shard_sha256', 'output_metadata_sha256'):
        assert all(digest(CHECKPOINT / name) == value for name, value in sealed[group].items())
    out = ROOT / 'round2' / f'eager-mtp-{args.attempt}'
    out.mkdir()
    save(out / 'production-before.json', before)
    save(out / 'eager-screen-config.json', screen)
    save(out / 'checkpoint.json', sealed)
    mount = '/experiment/' + source.relative_to(ROOT).as_posix()
    created = []
    try:
        for stage in ('stock', 'offload'):
            dest = out / stage
            dest.mkdir()
            name = f'strata-eager-mtp-{args.attempt}-{stage}'
            cfg = launch('w4', screen['slots'] if stage == 'offload' else None, False, mount)
            cfg['env']['STRATA_EAGER_MTP_DIAGNOSTIC'] = '1'
            cmd = cfg['command']
            cmd[cmd.index('--worker-extension-cls') + 1] = 'mtp_observer.MTPObserver'
            plan = launch_plan(16, args.depth, 4096, 'NONE')
            cmd += plan['argv'][-2:]
            cfg['graph'] = plan
            create(name, *cmd, env=cfg['env'])
            created.append((name, dest, cfg))
            if stage == 'offload':
                cfg['overlay_sha256'] = install_candidate(name, source)
                assert {k for k in screen['overlay_sha256'] if screen['overlay_sha256'][k] != cfg['overlay_sha256'][k]} == {'expert_offload/config.py'}
            save(dest / 'launch.json', cfg)
        now = info(PROD)
        assert now['Id'] == args.production_id and now['State']['Running']
        run(*DOCKER, 'stop', '-t', '60', args.production_id)
        for name, dest, cfg in created:
            try:
                run(*DOCKER, 'start', name)
                ready(18081, 420, name)
                (dest / 'hbm-ready.txt').write_bytes(subprocess.check_output(['npu-smi', 'info']))
                if dest.name == 'offload':
                    save(dest / 'offload-before.json', rpc('describe_routed_offload'))
                observe(dest, cfg, name)
                if dest.name == 'offload':
                    save(dest / 'offload-after.json', rpc('describe_routed_offload'))
                save(dest / 'status.json', {'completed': True})
            except Exception:
                save(dest / 'status.json', {'completed': False, 'error': traceback.format_exc()})
                raise
            finally:
                if info(name)['State']['Running']:
                    run(*DOCKER, 'stop', '-t', '25', name)
                capture_log(name, dest / 'engine.log')
    finally:
        try:
            for name, _, _ in created:
                if info(name)['State']['Running']:
                    run(*DOCKER, 'stop', '-t', '25', name)
        finally:
            if not info(args.production_id)['State']['Running']:
                run(*DOCKER, 'start', args.production_id)
            ready(18080, 520)
            save(out / 'production-restored.json', verify_prod(old, args.production_id, restored=True))


if __name__ == '__main__':
    main()
