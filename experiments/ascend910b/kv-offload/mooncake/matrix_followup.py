"""接续统一绑核的八档初筛。保留 64K C8 原有失败样本，单独复测读写缓冲。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import matrix


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--short-only',action='store_true',help='暂停长上下文时只跑 8K 和 16K')
    short_only=parser.parse_args().short_only
    os.chdir(matrix.ROOT)
    if not os.sched_getaffinity(0) <= set(range(32)) - {8,9,10,11}:
        raise RuntimeError('请通过 taskset -c 0-7,12-31 启动')
    with open('queue.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cells={c['id']:c for c in json.loads(matrix.CONFIG.read_text())}
        plan=[(8,24),(16,32)] if short_only else [(64,24),(16,32),(8,24)]
        for size,n in plan:
            for arm in ('GM','GMS'):
                if Path('pause').exists():return
                prefix=f'E3-{size}k-n{n}-c8-S3-fixed-{arm}'
                c=cells[prefix+'-r0'].copy()
                if size==64 and arm=='GMS':
                    prefix+='-buf2'
                    c['ssd_buffer_mib']=2048
                c.update(id=prefix+'-safe-r1',round=1)
                if size==64 and arm=='GM' and c['id'] not in matrix.results():
                    raise RuntimeError('缺少同轮 64K C8 的冻结基线')
                try:
                    r=matrix.run(c)
                except RuntimeError as err:
                    if '检查未通过' not in str(err):raise
                    print(c['id'],err,flush=True)
                    break
                out=Path('evidence')/r['run']
                assert '--cpuset-cpus=0-7,12-31' in json.loads((out/'command.json').read_text())
                if r['errors'] or not r.get('performance_valid',True):break
                print(r['id'],r['run'],r['target_seen'],r['restored'],flush=True)


if __name__=='__main__':main()
