"""Run the frozen full performance matrix on one Ascend device."""
import argparse
import collections
import concurrent.futures
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
import statistics
import subprocess as sp
import sys
import threading
import time
import urllib.request

from check_npu_idle import npu0_is_idle
from w8_service_cell import MANIFEST, observed, percentile, population, send, steady
import g6_compare_modes as vllm
from report_matrix import report

HERE = Path(__file__).resolve().parent
BOARD = HERE.parent
MIGRATION = BOARD.parent / 'strata-910b-migration-20261203'
DATASET = MIGRATION / 'project/round2/formal-inputs-242'
DOCKER = ['sudo', '-n', 'docker']
IMAGES = {
    'B0': 'sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802',
    'P': 'sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc',
    'V-G': 'sha256:83620f2513efb9de81ad65734d7e68449222e39da1e7604ee13197cf2a4ddcdc',
}
IMAGES['V-M'] = IMAGES['V-G']
PLAN = BOARD / 'host-budget.2nejYv/plan.json'
PLAN_SHA = '5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'
MODEL_SHA = '375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038'
ORDER = [('B0', 'P', 'PR', 'H1'), ('H1', 'PR', 'P', 'B0'), ('P', 'H1', 'B0', 'PR')]
SHORT = [(1024, 128, c) for c in (4, 8, 16)]
PRIMARY = [(length, 1024, c) for length in (8192, 16384) for c in (8, 16)]
CELLS = SHORT + PRIMARY + [(length, 1024, c)
    for length in (1024, 2048, 4096, 8192, 16384, 32768)
    for c in (1, 2, 4, 8, 16) if (length, 1024, c) not in PRIMARY]


def call(argv, timeout=60):
    return sp.check_output(argv, stderr=sp.STDOUT, text=True, timeout=timeout).strip()


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(path)


def seal(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def info(cid):
    return json.loads(call(DOCKER + ['inspect', cid]))[0]


def hbm_mib(report):
    for line in report.splitlines():
        columns = line.strip().strip('|').split('|')
        if len(columns) >= 3 and columns[0].strip() == '0' and re.fullmatch(r'[0-9a-fA-F:]+\.\d+', columns[1].strip()):
            match = re.search(r'(\d+)\s*/\s*(\d+)\s*$', columns[-1])
            if match:
                return int(match[1])
    return None


def allocation(startup):
    kv = re.search(r'KV Cache is allocated\. dtype: (\S+), #tokens: (\d+), K size: ([\d.]+) GB, V size: ([\d.]+) GB', startup)
    gdn = re.search(r'Mamba Cache is allocated\. max_mamba_cache_size: (\d+), conv_state size: ([\d.]+)GB, ssm_state size: ([\d.]+)GB', startup)
    if not (kv and gdn):
        return None
    return dict(dtype=kv[1], kv_tokens=int(kv[2]), kv_gib=float(kv[3])+float(kv[4]),
                gdn_slots=int(gdn[1]), gdn_gib=float(gdn[2])+float(gdn[3]))


def listening():
    return bool(call(['ss', '-Hlt', 'sport = :18082']))


def health():
    try:
        with urllib.request.urlopen(vllm.URL + '/health', timeout=3) as response:
            return response.status == 200
    except OSError:
        return False


def board_config(arm, state):
    image = IMAGES.get(arm)
    if image is None:
        image_file = HERE / f'{arm}.image'
        while not image_file.exists():
            print(f'waiting for {image_file.name}', flush=True)
            time.sleep(30)
        image = image_file.read_text().strip()
    if call(DOCKER + ['image', 'inspect', '-f', '{{.Id}}', image]) != image:
        raise ValueError(f'image digest mismatch: {image}')
    model = MIGRATION / 'models/w8-canonical'
    args = ['--network', 'host', '--shm-size', '8g', '--memory', '48g',
            '--memory-swap', '48g', '--ulimit', 'memlock=-1:-1',
            '-v', '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
            '-v', f'{model}:/model:ro', '-e', 'ASCEND_RT_VISIBLE_DEVICES=0']
    for dev in ('davinci0', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args += ['--device', '/dev/' + dev]
    if arm.startswith('V-'):
        args += ['-v', '/usr/local/dcmi:/usr/local/dcmi:ro', '-v',
                 '/etc/ascend_install.info:/etc/ascend_install.info:ro', '-e',
                 'HCCL_BUFFSIZE=512', '-e', 'OMP_NUM_THREADS=1', '-e',
                 'PYTORCH_NPU_ALLOC_CONF=expandable_segments:True']
        cmd = ['vllm', 'serve', '/model', '--host', '127.0.0.1', '--port', '18082',
               '--served-model-name', '/model', '--tensor-parallel-size', '1',
               '--quantization', 'ascend', '--max-model-len', '65536',
               '--max-num-seqs', '16', '--max-num-batched-tokens', '4096',
               '--gpu-memory-utilization', '0.90', '--no-enable-prefix-caching',
               '--cudagraph-metrics', '--seed', '42', '--additional-config',
               '{"enable_cpu_binding":true}']
        if arm == 'V-M':
            cmd += ['--speculative-config',
                    '{"method":"qwen3_5_mtp","num_speculative_tokens":2,"enforce_eager":true}']
        step = 3 if arm == 'V-M' else 1
        cmd += ['--compilation-config', json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',
                   cudagraph_capture_sizes=list(range(step, 16 * step + 1, step))))]
        return image, args, cmd
    args += ['-e', 'SGLANG_MAMBA_SSM_DTYPE=bfloat16', '--entrypoint', '/bin/bash']
    cmd = ['python3', '-u', '-m', 'sglang.launch_server', '--model-path', '/model',
           '--quantization', 'modelslim', '--host', '127.0.0.1', '--port', '18082',
           '--tp-size', '1', '--max-running-requests', '16', '--chunked-prefill-size',
           '16384', '--mem-fraction-static', '0.7731040624999999', '--disable-radix-cache',
           '--dtype', 'bfloat16', '--device', 'npu', '--random-seed', '42',
           '--max-total-tokens', '517376', '--decode-log-interval', '1']
    if arm == 'H1':
        cmd += ['--disable-cuda-graph']
    else:
        cmd += ['--cuda-graph-bs-decode', *map(str, range(1, 17)), '--disable-cuda-graph-padding']
    cache = state / f'cache-{arm}'
    if not cache.exists():
        seed = 'graph-compile-cache.BeQQjs' if arm == 'B0' else 'gather-graph.SVViTe'
        shutil.copytree(BOARD / seed / 'triton', cache)
    args += ['-v', f'{cache}:/root/.cache/sglang/triton']
    if arm != 'B0':
        # Keep the mapped pager directory scoped to this run.
        store = state / 'store'
        store.mkdir(exist_ok=True)
        env = dict(STRATA_W8_PAGED_SLOTS='160', STRATA_W8_SLOT_PLAN='/strata-slot-plan.json',
                   STRATA_W8_SLOT_PLAN_SHA256=PLAN_SHA, STRATA_W8_DEVICE_PAGER='1',
                   STRATA_W8_PUBLISH_PREFILL='1', STRATA_W8_GATHER_WAVE='1')
        if arm != 'P':
            env.update(STRATA_W8_REUSE_PREFILL='1', STRATA_W8_FUSED_DECODE='1')
        if arm == 'H1':
            env.update(STRATA_K_ROUTER_INPUT='1', STRATA_K_WEIGHT_FIRST='1', STRATA_K_NATIVE_SWIGLU='1')
        args += ['-v', f'{store}:/strata-store', '-v', f'{PLAN}:/strata-slot-plan.json:ro']
        for key, value in env.items():
            args += ['-e', f'{key}={value}']
    return image, args, ['-lc', 'exec "$@"', 'launch', *cmd]


def run_requests(inputs, output, c, path):
    rows = []
    with concurrent.futures.ThreadPoolExecutor(c) as pool, path.open('x') as log:
        jobs = (pool.submit(send, (i, prompt, output)) for i, prompt in enumerate(inputs))
        for job in concurrent.futures.as_completed(list(jobs)):
            row = job.result()
            rows.append(row)
            log.write(json.dumps(row) + '\n')
            log.flush()
    return rows


def sample(cid, stop, path):
    pid = info(cid)['State']['Pid']
    cg = Path('/sys/fs/cgroup') / next(x.split(':', 2)[2].lstrip('/')
        for x in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if x.startswith('0::'))
    with path.open('x') as stream:
        while not stop.is_set():
            row = dict(time=time.time(), start=time.monotonic())
            try:
                row['cgroup'] = {key: int((cg / key).read_text()) for key in
                                 ('memory.current', 'memory.peak', 'memory.swap.current')}
                stats = dict(line.split() for line in (cg / 'memory.stat').read_text().splitlines())
                row['cgroup'].update({k: int(stats[k]) for k in ('anon', 'file', 'unevictable', 'file_mapped')})
                row['rss_kib'] = sum(int(line.split()[1]) for line in
                    call(DOCKER + ['top', cid, '-eo', 'pid,rss'], 8).splitlines()[1:])
                report = call(['npu-smi', 'info'], 8)
                row['hbm_mib'] = hbm_mib(report)
                row['npu_smi'] = report
                row['running'] = vllm.metric(vllm.metrics(), vllm.RUNNING) if not stop.is_set() and path.name == 'v-samples.jsonl' else None
            except (OSError, ValueError, sp.SubprocessError) as exc:
                row['error'] = str(exc)
            row['end'] = time.monotonic()
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            stop.wait(2)


def run_cell(cid, arm, service, path, shape, spec, smoke=False):
    length, output, c = shape
    cell, inputs, population_seal = population(DATASET, spec, 'mixed-domain', length, c,
                                              output if output != 1024 else None)
    if smoke:
        inputs, output = inputs[:c], 16
        cell = {**cell, 'requests': c, 'output_tokens': output}
    save(path / 'manifest.json', dict(cell=cell, container=cid, arm=arm, smoke=smoke, **population_seal))
    warmup = run_requests([prompt[:256] for prompt in inputs[:c]], 8, c, path / 'warmup.jsonl')
    save(path / 'warmup-status.json', {'ok': sum(row['ok'] for row in warmup), 'total': len(warmup)})
    vp = arm.startswith('V-')
    before = vllm.metrics() if vp else ''
    if vp:
        (path / 'before.prom').write_text(before)
    sample_path = path / ('v-samples.jsonl' if vp else 'samples.jsonl')
    stop = threading.Event()
    sampler = threading.Thread(target=sample, args=(cid, stop, sample_path), daemon=True)
    sampler.start()
    start = stamp()
    try:
        rows = run_requests(inputs, output, c, path / 'requests.jsonl')
    finally:
        end = stamp()
        stop.set()
        sampler.join()
    log = call(DOCKER + ['logs', '--since', start, '--until', end, cid])
    buckets = None
    if vp:
        _, buckets = vllm.graph_dispatch(service, start, end)
    (path / 'server-window.log').write_text(log)
    ok = [row for row in rows if row['ok']]
    lo, hi = min(row['start'] for row in rows), max(row['end'] for row in rows)
    obs = observed(log)
    samples = [json.loads(line) for line in sample_path.read_text().splitlines()] if sample_path.exists() else []
    def peak(field):
        return max((s[field] for s in samples if s.get(field) is not None), default=None)
    obs['prefill_batches'] = dict(collections.Counter(int(n) for n in
        re.findall(r'Prefill batch, #new-seq: (\d+)', log)))
    obs['prefill_new_tokens'] = sum(int(n) for n in
        re.findall(r'Prefill batch, #new-seq: \d+, #new-token: (\d+)', log))
    result = dict(start_utc=start, end_utc=end, arm=arm, attempted=len(rows), ok=len(ok),
                  committed_tok_s=sum(r['received'] for r in ok) / (hi - lo),
                  steady_decode=steady(ok) if ok else None, observed=obs,
                  p50={k: percentile([r[k] for r in ok], .50) for k in ('ttft', 'tpot_ms', 'e2e')} if ok else {},
                  p95={k: percentile([r[k] for r in ok], .95) for k in ('ttft', 'tpot_ms', 'e2e')} if ok else {},
                  peak_hbm_mib=peak('hbm_mib'), peak_rss_kib=peak('rss_kib'),
                  peak_cgroup_bytes=max((s['cgroup']['memory.current'] for s in samples if 'cgroup' in s), default=None),
                  peak_running=peak('running') if vp else max(obs['decode_rows'], default=None),
                  observed_optimization_lines=[line for line in log.splitlines() if 'STRATA_' in line],
                  target_dispatch_buckets=buckets, full_requests=len(ok) == len(inputs))
    layout = allocation((service / 'startup.log').read_text())
    result['kv_gdn'] = layout
    result['idle_hbm_mib'] = hbm_mib((service / 'npu-before.txt').read_text())
    if all(value is not None for value in (result['peak_hbm_mib'], result['idle_hbm_mib'], layout)):
        result['net_non_kv_hbm_mib'] = (result['peak_hbm_mib'] - result['idle_hbm_mib']
                                         - 1024 * (layout['kv_gib'] + layout['gdn_gib']))
    else:
        result['net_non_kv_hbm_mib'] = None
    if vp:
        try:
            after = vllm.metrics()
            (path / 'after.prom').write_text(after)
            result['speculative_counter_delta'] = {}
            for key, name in vllm.COUNTERS.items():
                first, last = vllm.metric(before, name), vllm.metric(after, name)
                result['speculative_counter_delta'][key] = last - first if None not in (first, last) else None
        except OSError as exc:
            result['metrics_error'] = repr(exc)
    save(path / 'summary.json', result)
    return result


def measured(directory):
    last = directory / 'latest.json'
    if not last.exists():
        return False
    previous = json.loads(last.read_text())
    if previous['status'] != 'measured':
        return False
    summary = json.loads((directory / previous['attempt'] / 'summary.json').read_text())
    return summary.get('peak_hbm_mib') is not None


def service_cells(out, arm, todo, spec, smoke=False):
    before = call(['npu-smi', 'info'])
    if listening() or not npu0_is_idle(before):
        raise RuntimeError('port 18082 or NPU 0 already occupied')
    attempts = out / 'attempts'
    attempts.mkdir(exist_ok=True)
    service = attempts / f'{time.time_ns()}-{arm}'
    service.mkdir()
    image, args, cmd = board_config(arm, out.parents[1])
    name = 'strata-hybrid-' + service.name
    launch = DOCKER + ['run', '-d', '--pull=never', '--name', name, '--label',
                      'org.strata.experiment=combined-w8', *args, image, *cmd]
    save(service / 'launch.json', launch)
    (service / 'npu-before.txt').write_text(before)
    save(service / 'seals.json', dict(dataset=MANIFEST, model=MODEL_SHA, slot_plan=PLAN_SHA if arm in ('P', 'PR', 'H1') else None,
                                     driver=seal(Path(__file__)), client=seal(HERE/'w8_service_cell.py'), image=image))
    cid = call(launch, 180)
    (service / 'container.txt').write_text(cid + '\n')
    reclaimer = None
    try:
        assert info(cid)['Image'] == image
        if arm in ('P', 'PR', 'H1'):
            with (service / 'reclaim.log').open('x') as log:
                reclaimer = sp.Popen(['sudo', '-n', 'python3', str(BOARD / 'reclaim_startup.py'), str(service)],
                                      stdout=log, stderr=sp.STDOUT)
        deadline = time.monotonic() + 3600
        while not health():
            if not info(cid)['State']['Running'] or time.monotonic() >= deadline:
                raise RuntimeError(f'{arm} failed service startup')
            time.sleep(4)
        (service / 'npu-ready.txt').write_text(call(['npu-smi', 'info']))
        startup = call(DOCKER + ['logs', cid])
        (service / 'startup.log').write_text(startup)
        for shape, base in todo:
            print(f'{out.parent.name}/{arm} {shape} starting', flush=True)
            base.mkdir(exist_ok=True)
            attempt = base / str(time.time_ns())
            attempt.mkdir()
            try:
                summary = run_cell(cid, arm, service, attempt, shape, spec, smoke)
                print(f'{out.parent.name}/{arm} {shape} {summary["ok"]}/{summary["attempted"]} '
                      f'{summary["committed_tok_s"]:.3f} tok/s', flush=True)
                recorded = dict(attempt=attempt.name, status='measured' if summary['full_requests'] else 'incomplete')
            except Exception as exc:
                print(repr(exc), flush=True)
                recorded = dict(attempt=attempt.name, status='error', error=repr(exc))
            save(base / 'latest.json', recorded)
            aggregate(out.parents[1])
            if not info(cid)['State']['Running']:
                return
    finally:
        try:
            with (service / 'server.log').open('x') as log:
                sp.run(DOCKER + ['logs', cid], stdout=log, stderr=sp.STDOUT, timeout=120)
        finally:
            sp.run(DOCKER + ['stop', '-t', '30', cid], timeout=60, check=False)
            save(service / 'container.json', info(cid))
            (service / 'npu-after.txt').write_text(call(['npu-smi', 'info']))
            if reclaimer:
                reclaimer.wait(timeout=15)


def aggregate(state):
    data = []
    groups = collections.defaultdict(list)
    for directory in sorted(state.glob('round-*/*/*/latest.json')):
        round_name, arm, cell, _ = directory.relative_to(state).parts
        latest = json.loads(directory.read_text())
        row = dict(round=round_name, arm=arm, cell=cell, **latest)
        payload = directory.parent / latest.get('attempt', '') / 'summary.json'
        if payload.is_file():
            measurement = json.loads(payload.read_text())
            row['throughput'] = measurement['committed_tok_s']
            row['metrics'] = {k: measurement.get(k) for k in ('steady_decode', 'p50', 'p95', 'peak_hbm_mib', 'peak_rss_kib', 'peak_running', 'net_non_kv_hbm_mib', 'kv_gdn')}
            if latest['status'] == 'measured':
                groups[arm, cell].append(row)
        data.append(row)
    medians = {}
    fields = ('throughput', 'steady_decode', 'peak_hbm_mib', 'peak_rss_kib', 'peak_running', 'net_non_kv_hbm_mib')
    for (arm, cell), rows in groups.items():
        values = {field: [] for field in fields}
        for row in rows:
            values['throughput'].append(row['throughput'])
            metrics = row['metrics']
            if metrics['steady_decode']:
                values['steady_decode'].append(metrics['steady_decode']['tok_s'])
            for field in ('peak_hbm_mib', 'peak_rss_kib', 'peak_running', 'net_non_kv_hbm_mib'):
                if metrics[field] is not None:
                    values[field].append(metrics[field])
            for quantile in ('p50', 'p95'):
                for key, value in metrics[quantile].items():
                    values.setdefault(f'{key}_{quantile}', []).append(value)
        layouts = [item['metrics']['kv_gdn'] for item in rows]
        medians[f'{arm}/{cell}'] = dict(rounds=len(rows), layouts=layouts, **{k: statistics.median(v) if v else None for k, v in values.items()})
    for name, row in medians.items():
        baseline = medians.get('B0/' + name.split('/')[1])
        row['equal_kv_gdn'] = (all(v == baseline['layouts'][0] and v is not None for v in row['layouts'] + baseline['layouts'])
                               if baseline else None)
        row['ratio_vs_B0'] = row['throughput'] / baseline['throughput'] if baseline and baseline['throughput'] else None
    save(state / 'progress.json', dict(expected=9 if state.name.endswith('-smoke') else 414, statuses=dict(collections.Counter(r['status'] for r in data)),
                                     updated=stamp(), cells=data, medians=medians))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('state', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    spec_bytes = (DATASET / 'manifest.json').read_bytes()
    if hashlib.sha256(spec_bytes).hexdigest() != MANIFEST:
        raise ValueError('dataset digest mismatch')
    spec = json.loads(spec_bytes)
    cells = [population(DATASET, spec, 'mixed-domain', n, c, t if t != 1024 else None)[0]
             for n, t, c in CELLS]
    if args.dry_run:
        print(f'{len(cells) * 12} SGLang cells, {sum(x["requests"] for x in cells) * 12} requests')
        print(f'{len(SHORT) * 6} vLLM cells, {sum(x["requests"] for x in cells[:len(SHORT)]) * 6} requests')
        return
    if seal(PLAN) != PLAN_SHA or seal(MIGRATION / 'models/w8-canonical/quant_model_weights.safetensors.index.json') != MODEL_SHA:
        raise ValueError('model or slot-map digest mismatch')
    state = args.state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    schedule = [(r, arm, CELLS) for r, order in enumerate(ORDER, 1) for arm in order]
    schedule += [(r, arm, SHORT) for r in range(1, 4) for arm in (('V-M', 'V-G') if r == 2 else ('V-G', 'V-M'))]
    if args.smoke:
        schedule = [(1, arm, SHORT) for arm in ('P', 'PR', 'H1')]
    with (BOARD / 'service-qualification.WXjO1w/v2-board.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        aggregate(state)
        for r, arm, cells in schedule:
            out = state / f'round-{r}' / arm
            out.mkdir(parents=True, exist_ok=True)
            pending = []
            for shape in cells:
                n, t, c = shape
                directory = out / f'{n}-{t}-c{c}'
                if not measured(directory):
                    pending.append((shape, directory))
            for _ in range(2):
                if not pending:
                    break
                try:
                    service_cells(out, arm, pending, spec, args.smoke)
                except Exception as exc:
                    print(f'{r}/{arm} {exc!r}', flush=True)
                pending = [(shape, directory) for shape, directory in pending if not measured(directory)]
            for _, directory in pending:
                directory.mkdir(exist_ok=True)
                last = directory / 'latest.json'
                if not last.exists():
                    save(last, dict(status='unmeasured', error='service unavailable'))
            aggregate(state)
            if not args.smoke:
                report(state)
    print('queue ended', flush=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
