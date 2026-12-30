"""One host expert store. Register anonymous page-aligned backing only after filling it."""
import ctypes as C
import mmap
from pathlib import Path
import torch

class MappedBank:
    def __init__(self,rows,width):
        n=rows*width;assert n>0 and n%mmap.PAGESIZE==0
        self.size=n; self.view=mmap.mmap(-1,n); self.tensor=torch.frombuffer(self.view,dtype=torch.uint8).reshape(rows,width);self.ptr=self.tensor.data_ptr();self.registered=False;self.dva=0
    def register(self):
        acl=C.CDLL('libascendcl.so');ptr=C.c_void_p
        acl.aclrtHostRegisterV2.argtypes=[ptr,C.c_uint64,C.c_uint32];acl.aclrtHostGetDevicePointer.argtypes=[ptr,C.POINTER(ptr),C.c_uint32];acl.aclrtHostUnregister.argtypes=[ptr];self.acl=acl
        rc=acl.aclrtHostRegisterV2(self.ptr,self.size,2)
        if rc:raise RuntimeError(f'HostRegisterV2 bytes={self.size} rc={rc}')
        self.registered=True;address=ptr();rc=acl.aclrtHostGetDevicePointer(self.ptr,C.byref(address),0)
        if rc or not address.value:self.close();raise RuntimeError(f'HostGetDevicePointer rc={rc}')
        self.dva=address.value
    def close(self):
        if self.registered:
            torch.npu.synchronize();rc=self.acl.aclrtHostUnregister(self.ptr)
            if rc:raise RuntimeError(f'HostUnregister rc={rc}')
            self.registered=False;self.dva=0
        self.tensor=None;self.view.close()


def admit_layer(needed,layer):
    # memory.current includes reclaimable files. Do not rely on their immediate
    # eviction: cap non-reclaimable use + new bank + 3 GiB runtime headroom.
    cg=Path('/sys/fs/cgroup');cap=(cg/'memory.max').read_text().strip()
    if cap=='max' or int(cap)>48*2**30:raise RuntimeError('missing 48 GiB cgroup limit')
    st={k:int(v) for k,v in (i.split() for i in (cg/'memory.stat').read_text().splitlines())}
    used=int((cg/'memory.current').read_text());reclaim=max(0,st['inactive_file']-st['file_dirty']-st['file_writeback']); headroom=int(cap)-max(0,used-reclaim)
    if headroom<needed+3*2**30:raise MemoryError(f'layer {layer}: headroom {headroom}, requested {needed}')
    return headroom
