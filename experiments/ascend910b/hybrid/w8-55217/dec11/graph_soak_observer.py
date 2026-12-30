"""Sample the actual live graph pager and PyTorch allocators after runner dispatch."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch_npu

ROOT=Path('/evidence')
NEXT=0.0
ARMED=False
PAGERS=None
COUNTS=Counter()


def after_runner(runner,batch,output,replayed):
    global NEXT,ARMED,PAGERS
    if not (ROOT/'stability-active').exists():return
    if batch.forward_mode.is_decode():
        if not replayed:raise RuntimeError('eager decode fallback in graph stability window')
        COUNTS[len(batch.seq_lens)]+=1
    clock=time.monotonic()
    if clock<NEXT:return
    NEXT=clock+2
    if PAGERS is None:
        PAGERS=[layer._strata_paged for layer in runner.model.modules() if getattr(layer,'_strata_paged',None) is not None]
        assert len(PAGERS)==36 and sum(x.k for x in PAGERS)==6400-4*256
    if not ARMED:
        torch_npu.npu.reset_peak_memory_stats();torch_npu.npu.reset_peak_host_memory_stats();ARMED=True
    banks=[(p.layer,i,b) for p in PAGERS for i,b in enumerate(p.banks)];assert len(banks)==216
    assert all(b.registered and b.dva and b.ptr for _,_,b in banks)
    identity=[(l,i,b.size,b.ptr,b.dva) for l,i,b in banks]
    h=torch_npu.npu.host_memory_stats()
    row=dict(epoch=time.time(),peak_reserved=torch_npu.npu.max_memory_reserved(),peak_pinned=h['allocated_bytes.peak'],
             current_reserved=torch_npu.npu.memory_reserved(),current_pinned=h['allocated_bytes.current'],
             bank_bytes=sum(b.size for _,_,b in banks),bank_signature=hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
             actual_decode=dict(COUNTS))
    with (ROOT/'stability-allocator.jsonl').open('a') as f:print(json.dumps(row),file=f)
