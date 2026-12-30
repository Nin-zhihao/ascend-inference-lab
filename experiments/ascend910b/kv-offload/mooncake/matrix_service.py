"""矩阵单元：健康检查、退出与资源释放。"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time


def execute(cell, root):
    env=dict(os.environ,MATRIX_CELL=json.dumps(cell),KV_MIB=str(cell['kv_mib']),POOL_GIB='6',
             LOCAL_MIB='64',SSD_MIB='1024',FAST_FLUSH='1',LEASE_MS='2000',COLD_FILES='1')
    if cell.get('check'):env['CHECK_ONLY']='1'
    proc=sp.Popen([sys.executable,'-u','run_experiment.py',cell['arm']],cwd=root,env=env,stdout=sp.PIPE,text=True)
    out=Path(proc.stdout.readline().strip())
    if out.parent!=root/'evidence':raise RuntimeError('启动失败，请检查板卡锁和服务队列')
    cid=proc.stdout.readline().strip()
    print(cell['id'],out.name,flush=True)
    if len(cid)!=64:raise RuntimeError(f'{out.name} 启动器未返回容器')
    args=['sudo','-n','docker','exec',cid]
    try:
        warmed=released=False
        for _ in range(450):
            if proc.poll() is not None:raise RuntimeError('引擎提前退出')
            if not warmed and (out/'live.log').exists() and 'Loading safetensors checkpoint shards:' in (out/'live.log').read_text(errors='replace'):
                sp.run(args+['python3','-B','/exp/matrix_read.py'],timeout=450,check=True)
                warmed=True
            if warmed and not released and 'Loading weights took' in (out/'live.log').read_text(errors='replace'):
                sp.run(args+['python3','-B','/exp/matrix_read.py','--release'],timeout=60,check=True)
                released=True
            if sp.run(args+['curl','-sf','--max-time','3','http://127.0.0.1:18082/health'],stdout=sp.DEVNULL).returncode==0:break
            time.sleep(4)
        else:raise TimeoutError('等待引擎超时')
        with (out/'bench.log').open('x') as log:
            sp.run(args+['python3','-u','/exp/matrix_client.py'],stdout=log,stderr=sp.STDOUT,check=True,timeout=28800)
        time.sleep(11)
    finally:
        (out/'finish').touch()
        if proc.wait(timeout=110):raise RuntimeError('容器或监控异常结束')
        if 'No running processes' not in (out/'after.txt').read_text():raise RuntimeError('板卡仍被占用')
    return out
