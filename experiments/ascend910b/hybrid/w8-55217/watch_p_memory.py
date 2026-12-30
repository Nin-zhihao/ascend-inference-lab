#!/usr/bin/env python3
"""Read-only sampler scoped to the container recorded by this run."""
import argparse,json,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();cid=(a.run/'container.txt').read_text().strip();assert len(cid)==64
inspect=lambda:json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
container=inspect();assert container['Name']=='/strata-hybrid-'+a.run.name;pid=container['State']['Pid'];assert pid
cg=Path('/sys/fs/cgroup')/next(x.split(':',2)[2].lstrip('/') for x in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if x.startswith('0::'))
with (a.run/'cgroup.jsonl').open('x') as out:
    while (cg/'memory.current').exists():
        try:
            vals={k:int((cg/k).read_text()) for k in ['memory.current','memory.peak','memory.swap.current']};st=dict(i.split() for i in (cg/'memory.stat').read_text().splitlines());vals.update({k:int(st[k]) for k in ['anon','file','unevictable','file_mapped','file_dirty','file_writeback']});vals['host_available_kib']=int(next(i.split()[1] for i in Path('/proc/meminfo').read_text().splitlines() if i.startswith('MemAvailable:')));vals['time']=time.time();out.write(json.dumps(vals)+'\n');out.flush()
        except FileNotFoundError:break
        time.sleep(2)
