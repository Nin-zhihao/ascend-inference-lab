"""接续现有 E1，按单元断点运行；释放设备后恢复原联合任务。"""
import fcntl
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from matrix import ROOT, results


def restore(retry=True):
    board=ROOT.parents[1]/'strata-w8-55217'
    state=board/'combined-perf-20261215'
    lock=board/'service-qualification.WXjO1w/v2-board.lock'
    if 'No running processes' not in sp.check_output(['sudo','-n','npu-smi','info'],text=True):
        raise RuntimeError('设备非空闲，未恢复原任务')
    with lock.open() as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (state/'queue.log').open('a') as log:
        p=sp.Popen(['bash','combined/run_after_smoke.sh',state.name],cwd=board,start_new_session=True,
                   stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT)
    (state/'queue.pid').write_text(str(p.pid)+'\n')
    time.sleep(15)
    locks=sp.check_output(['lslocks','-n','-o','PID,PATH','--notruncate'],text=True)
    print('原队列',p.pid,'退出码',p.poll(),'板卡锁',[s for s in locks.splitlines() if lock.name in s])
    sp.run(['sudo','-n','docker','ps'])
    if p.poll()==-11 and retry and lock.name not in locks:
        print('原队列启动段错误，空闲检查后仅重试一次')
        restore(False)


def main():
    os.chdir(ROOT)
    with open('queue.lock','a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pid=int(sys.argv[1])
        while True:
            try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ')
            except FileNotFoundError:break
            if b'matrix.py run --stage E1' not in cmd:break
            time.sleep(10)
        try:
            rows=[x for x in results().values() if x['stage']=='E1']
            if len(rows)!=6:raise RuntimeError('E1 未跑完，检查 e1.log')
            if not any(x['external_kv_transfer'] for x in rows if x['arm']=='GMS') and any(x['local_compute']>x['sessions']*1152 for x in rows):
                raise RuntimeError('存在重算但无外部命中，需要定位')
            import json
            from matrix import CONFIG,schedule
            cells=[c for c in json.loads(CONFIG.read_text()) if c['stage']!='smoke']
            def priority(c):
                if c['stage']=='E3':return {(16,16):0,(64,8):1,(16,8):2,(8,8):3}[c['tokens']//1024,c['follow']]
                if c['stage']=='capacity':return 5
                if c['stage']=='E2':return 6 if c['tokens']==131072 else 4
                return 7
            schedule(sorted(cells,key=priority),'all',None)
            print('矩阵已暂停' if Path('pause').exists() else '矩阵结束')
        finally:
            restore()


if __name__=='__main__':main()
