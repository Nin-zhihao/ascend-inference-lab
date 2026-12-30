"""Run on the idle 950 host; emit both endpoint logs to stdout."""
import subprocess as sp
import re
import time


def health():
    text = sp.check_output(['npu-smi', 'info'], text=True)
    rows = [line for line in text.splitlines() if '950PR' in line]
    print(*rows, sep='\n', flush=True)
    if len(rows) != 4 or not all(' OK ' in line for line in rows):
        raise SystemExit('health gate')


def test(index, mode, pairs, jets, size):
    health()
    jobs = []
    for client in (0, 1):
        for server in pairs:
            dev = server + client
            cmd = f'timeout 17 hccn_tool -t -urma_perftest -i {dev} -d udmac0d0e2 -type {mode}_bw -B --ctp -J {jets} -D 6 -s {size} --eid_idx 3 -P {23100+index*4+server}'
            if client:
                cmd += f' -S ::10:0:dfdf:{20+server}'
            print(time.time(), cmd, flush=True)
            jobs.append(sp.Popen(cmd.split(), stdout=sp.PIPE, stderr=sp.STDOUT, text=True))
        if not client:
            time.sleep(2)
    valid = True
    for job in jobs:
        log = job.communicate()[0]
        print(log, 'rc', job.returncode, flush=True)
        match = re.search(rf'^\s*{size}\s+\d+\s+[\d.]+\s+([\d.]+)', log, re.M)
        valid &= bool(not job.returncode and match and float(match[1]) > 0 and f'URMA_{mode.upper()} Bidirectional' in log and re.search(rf'Number of jettys\s*:\s*{jets}\b', log))
    health()
    if not valid:
        raise SystemExit('invalid endpoint')


if __name__ == '__main__':
    for i, config in enumerate([('write',[0],1,1048576), ('read',[0],1,1048576),
                                ('write',[0,2],1,1048576), ('read',[0,2],1,1048576),
                                ('write',[0],2,262144), ('write',[0],2,1048576)]):
        test(i, *config)
