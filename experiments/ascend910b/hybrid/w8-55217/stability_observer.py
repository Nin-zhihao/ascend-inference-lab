"""Periodic allocator measurements in the actual eager scheduler worker during G5."""
import json,time
from pathlib import Path
import torch,torch_npu


def observe(config):
    root=Path(config['root']);next_sample=0.;armed=False
    def hook(module,args,out):
        nonlocal next_sample,armed
        now=time.monotonic()
        if now<next_sample:return
        next_sample=now+2
        if not (root/'stability-active').exists():return
        npu=torch_npu.npu
        if not armed:
            npu.reset_peak_memory_stats();npu.reset_peak_host_memory_stats();armed=True
        host=npu.host_memory_stats()
        with (root/'stability-allocator.jsonl').open('a') as f:
            f.write(json.dumps(dict(epoch=time.time(),reserved=npu.memory_reserved(),pinned=host['allocated_bytes.current'],peak_reserved=npu.max_memory_reserved(),peak_pinned=host['allocated_bytes.peak']))+'\n')
    return hook
