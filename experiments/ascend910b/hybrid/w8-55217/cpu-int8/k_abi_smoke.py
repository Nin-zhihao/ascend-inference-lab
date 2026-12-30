"""CPU-only ABI and math smoke from the exact K runtime image, no NPU visible."""
import ctypes as C,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
pkg=Path('/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe');sys.path.insert(0,str(pkg));from strata_cpu.cpu_executor import CpuInt8Executor
root=Path('/probe');cpu=CpuInt8Executor('/model');trace=torch.load(root/'b0-eager-w8-statefix.vxbUdO/route-c8-00-003.pt',weights_only=True);x,ids,weights=[trace[k] for k in ('x','ids','weights')];z=cpu.run(0,x,ids,ids.unique().tolist());ref=trace['output'];y=(z*weights.float()[:,:,None]).sum(1).bfloat16();assert torch.allclose(y,ref,rtol=.01,atol=.01)
lib=Path(cpu.lib._name);print(json.dumps(dict(path=str(lib),sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),isa=cpu.lib.w8_isa_mask(),selected_cpu=cpu.affinity,rows=len(x),routes=ids.numel(),cached_pack_bytes=cpu.bytes,cache_budget=cpu.budget,max_abs=float((y.float()-ref.float()).abs().max()),relative_l2=float((y.float()-ref.float()).norm()/ref.float().norm())),indent=2));cpu.pool.shutdown()
