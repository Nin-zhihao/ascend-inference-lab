"""Reclaim pages only inside the named no-swap experiment cgroup during startup."""
import errno
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    out = Path(sys.argv[1]).resolve(); cid = (out/'container.txt').read_text().strip()
    run = json.loads(subprocess.check_output(['docker','inspect',cid]))[0]
    assert run['Id']==cid and run['Name']=='/strata-hybrid-'+out.name and run['HostConfig']['Memory']==run['HostConfig']['MemorySwap']==48*2**30
    pid=run['State']['Pid']; assert pid>0
    rel=next(line.split(':',2)[2] for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if line.startswith('0::'))
    group=Path('/sys/fs/cgroup')/rel.lstrip('/')
    assert cid in group.name and (group/'memory.swap.max').read_text().strip()=='0'
    with (out/'reclaim.jsonl').open('x') as log:
        while not (out/'npu-ready.txt').exists():
            try:
                current=int((group/'memory.current').read_text());stat=dict(line.split() for line in (group/'memory.stat').read_text().splitlines());st={k:int(v) for k,v in stat.items()}
                clean=max(0,st['file']-max(st['file_mapped'],st['shmem'])-st['file_dirty']-st['file_writeback'])
                if current>=40*2**30 and clean>=2*2**30:
                    request=min(4*2**30,clean); rc=0
                    try:
                        (group/'memory.reclaim').write_text(str(request))
                    except OSError as exc:
                        if exc.errno!=errno.EAGAIN:raise
                        rc=exc.errno
                    log.write(json.dumps(dict(time=time.time(),current=current,eligible_estimate=clean,requested=request,after=int((group/'memory.current').read_text()),rc=rc,stat=st))+'\n');log.flush()
            except FileNotFoundError:
                break
            time.sleep(.5)


if __name__=='__main__':main()
