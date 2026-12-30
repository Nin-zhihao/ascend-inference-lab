"""串行运行同一镜像上的 ACL Graph、MTP2 与 KV 卸载组合。"""
import os
from pathlib import Path
import subprocess
import sys


def run(arm, length):
    if arm not in {'G', 'GM', 'GS', 'GMS'} or length not in {'128', '1024'}:
        raise ValueError((arm, length))
    env = dict(os.environ)
    env.setdefault('KV_MIB', '2304')
    env['COLD_FILES'] = '1' if 'S' in arm else '0'
    if 'S' in arm:
        env.setdefault('POOL_GIB', '6')
        env.update(LOCAL_MIB='64', SSD_MIB='1024', LEASE_MS='2000', FAST_FLUSH='1')
    print(f'{arm} {length} KV_MIB={env["KV_MIB"]}', flush=True)
    subprocess.run([sys.executable, 'measure.py', arm, 'E1-o6ij9ss3', length],
                   env=env, cwd=Path(__file__).resolve().parent, check=True)


if __name__ == '__main__':
    for job in sys.argv[1:]:
        run(*job.split(':'))
