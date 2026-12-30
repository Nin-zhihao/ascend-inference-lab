"""Bounded pinned host staging for six-field ACL copies on the consumer stream."""
import torch
from sglang.kernels.ops.moe import paged_experts_npu as paging
WIDTHS=(2097152,2048,4096,1048576,4096,8192)

class StagedRows:
    def __init__(self):
        # One shared ring per worker, never per-layer. No conversion/repacking.
        self.storage=torch.empty((2,sum(WIDTHS)),dtype=torch.uint8,pin_memory=True)
        self.events=[torch.npu.Event() for _ in range(2)];self.busy=[False,False];self.next=0;self.poisoned=False;self.waits=0;self.submits=0
    def enqueue(self,hosts,slots,expert,victim):
        if self.poisoned:raise RuntimeError('discard failed W8 staging ring')
        i=self.next;self.next=1-i;stream=torch.npu.current_stream(slots[0].device)
        try:
            if self.busy[i]:
                if not self.events[i].query():self.waits+=1;self.events[i].synchronize()
                self.busy[i]=False
            offset=0
            for src,dst,w in zip(hosts,slots,WIDTHS,strict=True):
                row=src[expert];assert row.dtype==torch.uint8 and row.numel()==w
                buf=self.storage[i,offset:offset+w];buf.copy_(row);offset+=w
                paging.npu_copy_storage_h2d(dst,buf.view(1,-1),slot_offset=victim,num_rows=1,non_blocking=True);self.submits+=1
            self.events[i].record(stream);self.busy[i]=True
        except BaseException:
            self.poisoned=True
            # Previous fields may already be queued; the buffers remain owned by
            # the poisoned ring. Never reuse their contents on an error path.
            raise

_RING=None
def get_ring():
    global _RING
    if _RING is None:_RING=StagedRows()
    return _RING
