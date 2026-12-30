"""Bounded, process-owned page-aligned host buffers and arch22 CANN 9 mapped DVAs."""
import ctypes as C
import mmap
import torch


class MappedRows:
    def __init__(self, source):
        self.acl = C.CDLL('libascendcl.so'); ptr = C.c_void_p
        self.acl.aclrtHostRegisterV2.argtypes = [ptr, C.c_uint64, C.c_uint32]
        self.acl.aclrtHostGetDevicePointer.argtypes = [ptr, C.POINTER(ptr), C.c_uint32]
        self.acl.aclrtHostUnregister.argtypes = [ptr]
        n = source.numel(); size = ((n + mmap.PAGESIZE-1)//mmap.PAGESIZE)*mmap.PAGESIZE
        self.map = mmap.mmap(-1,size); self.tensor = torch.frombuffer(self.map,dtype=torch.uint8,count=n).reshape_as(source)
        self.tensor.copy_(source); self.ptr=self.tensor.data_ptr(); self.registered=False
        try:
            self.check('register',self.acl.aclrtHostRegisterV2(self.ptr,size,2)); self.registered=True
            address=ptr(); self.check('lookup',self.acl.aclrtHostGetDevicePointer(self.ptr,C.byref(address),0))
            if not address.value: raise RuntimeError('Empty device-visible pointer')
            self.address=address.value
        except BaseException:
            self.close(); raise

    @staticmethod
    def check(stage,rc):
        if rc: raise RuntimeError(f'{stage}: aclError {rc}')

    def close(self):
        if self.registered:
            torch.npu.synchronize(); self.check('unregister',self.acl.aclrtHostUnregister(self.ptr)); self.registered=False
        self.tensor=None; self.map.close()
