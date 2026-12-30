"""Run frozen C8 controls in the existing isolated container, then restore."""
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

ROOT = Path('/home/armuser/strata-910b-poc-20261116')
CONTAINER = 'strata-910b-e0-20261116'
EVIDENCE = ROOT / 'evidence'
OUT = ROOT / 'round2/c8-controls-01'
DOCKER = ('sudo', '-n', 'docker')


def run(*args):
    subprocess.run(args, check=True)


def host_script(script, *args):
    run('python3', str(ROOT / script), *args)


def healthy():
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        try:
            with urlopen('http://127.0.0.1:18081/health', timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(3)
    raise TimeoutError('isolated engine did not become healthy')


def main():
    host_script('window.py', 'preview')
    OUT.mkdir(parents=True)
    corpus = json.loads((EVIDENCE / 'e4-screen-inputs/manifest.json').read_bytes())
    try:
        host_script('window.py', 'stop')
        for attempt, mode, policy in (('201', 'b0-original', None), ('202', 'candidate', 'prefetch'),
                                      ('203', 'candidate', 'cache')):
            phase = f'e3-{mode}-{attempt}'
            print(f'Launching {phase} {policy}', flush=True)
            run(*DOCKER, 'start', CONTAINER)
            launch_args = (policy, '128') if policy else ()
            host_script('launch_candidate_remote.py', attempt, mode, *launch_args)
            healthy()
            launch_path = EVIDENCE / f'{phase}-launch.json'
            launch = json.loads(launch_path.read_bytes())
            (OUT / launch_path.name).write_bytes(launch_path.read_bytes())
            if policy:
                host_script('run_screen_cell_remote.py', phase, 'diagnostic')
            else:
                for domain in ('same-domain', 'mixed-domain'):
                    for temperature in ('cold', 'hot'):
                        label = f'{phase}-{domain}-{temperature}-diagnostic'
                        freeze = EVIDENCE / f'{label}-freeze.json'
                        with freeze.open('x') as stream:
                            json.dump({'engine_launch': launch, 'input_tokens': 1024,
                                       'input_sha256': corpus['files'][domain]['sha256'],
                                       'phase': 'round2 C8 diagnostic'}, stream)
                        run(*DOCKER, 'exec', CONTAINER, 'python3', '/experiment/benchmark.py',
                            '--inputs', f'/experiment/evidence/e4-screen-inputs/{domain}.json',
                            '--freeze', f'/experiment/evidence/{freeze.name}',
                            '--output', f'/experiment/evidence/{label}', '--concurrency', '8',
                            '--requests', '8', '--output-tokens', '32')
            for source in sorted(EVIDENCE.glob(f'{phase}-*-diagnostic/summary.json')):
                (OUT / f'{source.parent.name}.json').write_bytes(source.read_bytes())
            if policy:
                for source in sorted(EVIDENCE.glob(f'{phase}-*-diagnostic-stats.json')):
                    (OUT / source.name).write_bytes(source.read_bytes())
            run(*DOCKER, 'stop', '-t', '30', CONTAINER)
    finally:
        host_script('window.py', 'restore')
        host_script('production_verify_remote.py', 'restored', 'round2-c8-01')
        restored = EVIDENCE / 'production-restored-verify-round2-c8-01.json'
        (OUT / 'production-restored.json').write_bytes(restored.read_bytes())


if __name__ == '__main__':
    main()
