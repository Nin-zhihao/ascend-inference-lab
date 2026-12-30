"""Follow the exact experimental cgroup through service initialization and exit."""
import json
import subprocess
import sys
import time
from pathlib import Path


def fields(path):
    return {k.rstrip(':'): int(v.split()[0]) for k, v in (s.split(None, 1) for s in path.read_text().splitlines()) if v.split()[0].isdigit()}


def sample(run):
    cid = (run/'container.txt').read_text().strip()
    spec = json.loads(subprocess.check_output(['docker', 'inspect', cid]))[0]
    assert spec['Id'] == cid and spec['Name'] == '/strata-' + run.name
    assert spec['HostConfig']['Memory'] == spec['HostConfig']['MemorySwap'] == 48*2**30
    root = Path('/proc') / str(spec['State']['Pid'])
    path, = [s[3:] for s in (root/'cgroup').read_text().splitlines() if s.startswith('0::')]
    assert cid in path
    cg = Path('/sys/fs/cgroup') / path.lstrip('/')
    with (run/'startup-memory.jsonl').open('x') as out:
        while (cg/'memory.current').is_file():
            try:
                rec = {k: int((cg/k).read_text()) for k in ('memory.current','memory.peak','memory.max','memory.swap.current')}
                rec['events'] = fields(cg/'memory.events'); mem = fields(Path('/proc/meminfo')); rec['host_kib'] = {k:mem[k] for k in ('MemAvailable','Mlocked','Unevictable')}
                rec['process_kib'] = {}
                for pid in (cg/'cgroup.procs').read_text().split():
                    try:
                        status = (Path('/proc')/pid/'status').read_text().splitlines(); rec['process_kib'][pid] = {x.split(':')[0]:int(x.split()[1]) for x in status if x.startswith(('VmRSS:', 'VmLck:', 'VmPin:'))}
                    except (FileNotFoundError,ProcessLookupError): pass
                rec['time'] = time.time(); out.write(json.dumps(rec)+'\n'); out.flush()
            except FileNotFoundError: break
            time.sleep(1)


if __name__ == '__main__':
    sample(Path(sys.argv[1]))
