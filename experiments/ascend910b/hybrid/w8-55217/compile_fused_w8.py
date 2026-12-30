"""Compile only, from installed Triton-Ascend into npubin without a device context."""
import argparse,hashlib,json,os
from unittest.mock import patch
from triton.backends.ascend.driver import NPUUtils
from triton.backends.ascend.utils import get_ascend_arch_from_env
from pathlib import Path
import triton
from triton.compiler import ASTSource,compile
from triton.backends.compiler import GPUTarget
from fused_page_in_w8 import fused_w8_rows
p=argparse.ArgumentParser();p.add_argument('arch');p.add_argument('out',type=Path);a=p.parse_args();sig=dict(host='*i64',dest='*i64',src='*i32',dst='*i32',count='*i32')
os.environ['TRITON_ASCEND_ARCH']=a.arch;assert get_ascend_arch_from_env()==a.arch
# The pinned A2 compiler queries a live device even with an explicit target.
# Supply just the target-name query, never device handles or a fabricated run.
with patch.object(NPUUtils,'get_arch',lambda self:a.arch):
    k=compile(ASTSource(fused_w8_rows,sig),target=GPUTarget('npu',a.arch,0))
assert k.kernel and k.module is None;out=a.out; (out/'fused.npubin').write_bytes(k.kernel);(out/'fused.ttir').write_text(k.asm['ttir']);(out/'offline.json').write_text(json.dumps(dict(compiler=triton.__version__,arch=k.metadata.target.arch,sha256=hashlib.sha256(k.kernel).hexdigest(),bytes=len(k.kernel),module_loaded=False,device_query_override='get_arch only, compile-time target',signature=sig),indent=2))
