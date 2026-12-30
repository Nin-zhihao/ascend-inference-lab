"""ARM 独立复测与八档初筛：同一批材料只冻结一次，逐单元续跑。"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

root = Path(__file__).resolve().parent


def plan():
    cells = json.loads((root.parent/'long-v2/configs/matrix.json').read_text())
    for stage in ('E5', 'E2'):
        for c in cells:
            if c['stage'] != stage or c['arm'] not in ('GM','GMS'):
                continue
            if stage == 'E5' and (c['tokens']//1024,c['follow']) not in ((16,16),(64,8)):
                continue
            yield c


def valid(folder, c):
    r = json.loads((folder/'summary.json').read_text())
    if (r['id'] != c['id'] or r['errors'] or not r.get('performance_valid',True)
            or r['swap'] or r['write_errors'] or not r['acl'] or r['n'] != c['sessions']*c['groups']):
        raise RuntimeError(f'需要复核 {folder}')
    print('DONE',folder.name,r['ttft'],r['throughput'],r['restored'],r['target_seen'],r.get('quality_ok'),flush=True)
    return r


def run(state):
    refs = {}
    for c in plan():
        name = c['id']
        key = c['stage'],c['tokens']
        ref = refs.get(key)
        marker = state/name
        if not marker.exists():
            env = dict(os.environ, ARM_CELL=name, ARM_SSD_GIB='8', ARM_SSD_BUFFER_GIB='1')
            if ref:
                env['ARM_REF'] = str(ref)
            if c['arm']=='GMS':
                assert ref
                k = c['tokens']//1024
                size,buf = (48,4) if k==128 else (48,2) if k==64 else (24,1) if k>=16 else (8,1)
                env.update(ARM_SSD_GIB=str(size), ARM_SSD_BUFFER_GIB=str(buf))
            prior = set(root.glob(name+'-*'))
            print('START', name,flush=True)
            sp.run([sys.executable,'-u',str(root/'run.py')],env=env,check=True)
            folder, = set(root.glob(name+'-*'))-prior
        else:
            folder = root/marker.read_text().strip()
        r = valid(folder,c)
        if ref and r['reference_run'] != ref.name:
            raise ValueError('历史来源错误')
        if not marker.exists():
            marker.write_text(folder.name)
        if not ref:
            assert c['arm']=='GM'
            refs[key]=folder
    print('COMPLETE',flush=True)


if __name__=='__main__':
    import fcntl
    lock = (root/'repeat.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=root/sys.argv[1]
    state.mkdir(exist_ok=True)
    if len(sys.argv)>2:
        first=root/sys.argv[2]
        while Path('/proc',sys.argv[3]).exists():
            time.sleep(5)
        c=next(plan())
        valid(first,c)
        (state/c['id']).write_text(first.name)
    run(state)
