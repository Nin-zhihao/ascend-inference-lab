"""Measure the frozen text and image G1 corpus on a stock/frozen eager pair."""
import argparse
import json
from pathlib import Path
import subprocess
import traceback

from run_routing_tasks_remote import launch
from run_w4_gate_remote import (CHECKPOINT, DOCKER, EVIDENCE, IMAGE, PROD, ROOT, SHARED, capture_log,
                                create, digest, info, install_candidate, read, ready, rpc, run, save, verify_prod)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt', type=int)
    p.add_argument('production_id')
    p.add_argument('selection', type=Path)
    args = p.parse_args()
    source = Path(__file__).resolve().parent
    screen = read(args.selection)
    quant, slot = screen['quant'], screen['slots']
    freeze = read(args.selection.parent / 'freeze.json')
    expected = freeze['selections'][quant]['candidate_sha256']
    assert digest(args.selection) == expected
    old = read(EVIDENCE / 'production-before-restart-verify.json')['status']
    before = verify_prod(old, args.production_id)
    assert before['health'] == 200 and not info(SHARED)['State']['Running'] and info(SHARED)['Image'] == IMAGE
    if quant == 'w4':
        sealed = read(source / 'w4-output-v3-manifest.json')
        for group in ('shard_sha256', 'output_metadata_sha256'):
            assert all(digest(CHECKPOINT / name) == value for name, value in sealed[group].items())
    else:
        sealed = read(source / 'baseline-manifest.json')['frozen_checkpoint_files']
        checkpoint = next(Path(m['Source']) for m in info(SHARED)['Mounts'] if m['Destination'] == '/models/35b')
        assert all(digest(checkpoint / name) == item['sha256'] for name, item in sealed.items())
    assert digest(EVIDENCE / 'g1-frozen.json') == freeze['g1_contract_sha256']
    g1 = read(EVIDENCE / 'g1-frozen.json')
    assert len(g1['text']) == 200 and len(g1['image']) == 100
    assert all(s['steps'] == 32 for kind in ('text', 'image') for s in g1[kind])
    assert all(digest(ROOT / 'g1-frames' / s['filename']) == s['sha256'] for s in g1['image'])
    out = ROOT / 'round2' / f'g1-{quant}-{args.attempt}'
    out.mkdir()
    save(out / 'production-before.json', before)
    save(out / 'candidate.json', screen)
    save(out / 'checkpoint.json', sealed)
    prefix = f'r2-{quant}-{args.attempt}-'
    for mode in ('b0', 'candidate'):
        assert not list(EVIDENCE.glob(f'e3-logits-g1-{mode}-{prefix}*'))
    mount = '/experiment/' + source.relative_to(ROOT).as_posix()
    created = []
    try:
        for stage in ('b0', 'candidate'):
            dest = out / stage
            dest.mkdir()
            name = f'strata-r2-g1-{args.attempt}-{quant}-{stage}'
            config = launch(quant, slot if stage == 'candidate' else None, False, mount)
            if stage == 'candidate':
                # Check all non-observer argv against the freeze, not only the slot count.
                compare = config['command'].copy()
                compare[compare.index('--worker-extension-cls') + 1] = screen['command'][screen['command'].index('--worker-extension-cls') + 1]
                assert compare == screen['command']
            observer = config['command'].index('--worker-extension-cls') + 1
            config['command'][observer] = 'route_observer.RouteObserver' if stage == 'candidate' else 'kv_observer.KVObserver'
            create(name, *config['command'], env=config['env'])
            created.append((name, stage, dest))
            if stage == 'candidate':
                config['overlay_sha256'] = install_candidate(name, source)
                assert config['overlay_sha256'] == screen['overlay_sha256']
            save(dest / 'launch.json', config)
        now = info(PROD)
        assert now['Id'] == args.production_id and now['State']['Running']
        run(*DOCKER, 'stop', '-t', '60', args.production_id)
        for name, stage, dest in created:
            try:
                run(*DOCKER, 'start', name)
                ready(18081, 480, name)
                save(dest / 'kv.json', rpc('describe_frozen_kv'))
                if stage == 'candidate':
                    save(dest / 'offload-before.json', rpc('describe_routed_offload'))
                with (dest / 'suite.log').open('xb') as log:
                    run(*DOCKER, 'exec', name, 'python3', '/experiment/g1_suite.py', stage,
                        '--prefix', prefix, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
                if stage == 'candidate':
                    save(dest / 'offload-after.json', rpc('describe_routed_offload'))
                save(dest / 'status.json', dict(status='COMPLETED', prefix=prefix, corpus_sha256=digest(EVIDENCE / 'g1-frozen.json')))
            except Exception:
                save(dest / 'status.json', dict(status='FAIL', prefix=prefix, failure=traceback.format_exc()))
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
