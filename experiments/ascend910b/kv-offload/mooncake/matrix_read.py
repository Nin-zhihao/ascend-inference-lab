"""仅在加载期间预读只读权重，避免小页缺失拖慢容器启动。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import sys


def read_band(job):
    path,offset=job
    with path.open('rb') as f:
        f.seek(offset)
        return sum(len(f.read(2**20)) for _ in range(64))


if __name__=='__main__':
    if '--release' in sys.argv:
        for p in sorted(Path('/model').glob('*.safetensors')):
            with p.open('rb') as f:
                os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        print('已请求回收只读权重文件页',flush=True)
        sys.exit(0)
    with ThreadPoolExecutor(8) as pool:
        for p in sorted(Path('/model').glob('*.safetensors')):
            size=p.stat().st_size
            if sum(pool.map(read_band,[(p,i) for i in range(0,size,64*2**20)]))!=size:
                raise IOError(p.name)
