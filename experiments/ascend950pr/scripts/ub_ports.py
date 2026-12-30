import concurrent.futures as cf
import json
import re
import statistics
import subprocess as sp
import time


def check():
    text = sp.check_output(['npu-smi', 'info'], text=True)
    rows = [r for r in text.splitlines() if '950PR' in r]
    print(time.time(), rows, flush=True)
    if len(rows) != 4 or any(' OK ' not in r for r in rows) or text.count('No running processes') != 4:
        raise SystemExit('health or occupancy')


def sample(port):
    start = time.monotonic()
    result = sp.run(f'hccn_tool -g -bandwidth -i 0 -u 0 -p {port} -time 1000'.split(),
                    capture_output=True, text=True, timeout=6)
    return [port, start, time.monotonic(), result.returncode, result.stdout + result.stderr]


def run(idx, mode, size, jets, cq, depth=128):
    check()
    jobs = []
    for card in (0, 1):
        cmd = f'timeout 23 hccn_tool -t -urma_perftest -i {card} -d udmac0d0e2 -type {mode}_bw -B --ctp -O 1 -J {jets} -Q {cq} -D 10 -s {size} --eid_idx 3 -P {24500+idx}'
        if card:
            time.sleep(2)
            cmd += ' -S ::10:0:dfdf:20'
        cmd += f' -T {depth}'
        print(cmd, flush=True)
        jobs.append(sp.Popen(cmd.split(), stdout=sp.PIPE, stderr=sp.STDOUT, text=True))
    time.sleep(3)
    totals = []
    with cf.ThreadPoolExecutor(3) as pool:
        for _ in range(3):
            samples = list(pool.map(sample, [4, 5, 6]))
            print(json.dumps(samples), flush=True)
            if min(x[2] for x in samples) - max(x[1] for x in samples) < .95 or any(j.poll() is not None for j in jobs):
                continue
            values = []
            for _, start, end, rc, text in samples:
                fields = dict(re.findall(r'Bandwidth (TX|RX):\s*([0-9.]+) MB/sec', text))
                if not rc and len(fields) == 2 and end-start < 1.5:
                    values.extend(map(float, fields.values()))
            if len(values) == 6 and min(values) > 0:
                totals.append(sum(values))
    rates = []
    for job in jobs:
        log = job.communicate()[0]
        print(log, 'rc', job.returncode, flush=True)
        m = re.search(rf'^\s*{size}\s+\d+\s+[\d.]+\s+([\d.]+)', log, re.M)
        if not job.returncode and m and f'URMA_{mode.upper()} Bidirectional' in log and re.search(rf'Number of jettys\s*:\s*{jets}\b', log):
            rates.append(float(m[1]))
    check()
    if len(rates) != 2 or min(rates) <= 0 or max(rates) > 1.02*min(rates):
        raise SystemExit('endpoint mismatch')
    print('RESULT', idx, mode, size, jets, cq, rates, totals, statistics.median(totals) if totals else None, flush=True)


if __name__ == '__main__':
    for idx, args in enumerate([('write',1048576,1,100), ('write',262144,2,16),
                                ('read',1048576,1,100), ('write',1048576,2,16)]):
        run(idx, *args)
    for idx, (size, jets) in enumerate([(65536,1),(131072,2),(524288,1),(1048576,1)],10):
        run(idx, 'write', size, jets, 8, 256)
    for start, cases in [(20, [(8192,1,8),(16384,1,8),(32768,1,8),(32768,2,8),(32768,1,1)]),
                         (30, [(65536,2,8),(65536,1,1),(81920,1,8),(65536,1,64)])]:
        for idx, args in enumerate(cases, start):
            run(idx, 'write', *args, 256)
    for idx, (mode, cq) in enumerate([('write',8),('write',1),('read',1)] * 3, 40):
        run(idx, mode, 65536, 2, cq, 256)
