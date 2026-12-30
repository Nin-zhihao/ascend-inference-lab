"""Apply the reviewed diff in the disposable ARM container before vLLM starts."""
import hashlib
from pathlib import Path
import subprocess
import sys


target = Path('/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py')
before = hashlib.sha256(target.read_bytes()).hexdigest()
if before != 'b152fab592743ca26cb45d01f6ad58299ff189c160d93d1335f2052b08622620':
    raise RuntimeError('unexpected scheduler source: ' + before)
fixed = subprocess.check_output(['patch', '--quiet', '--batch', '--fuzz=0', '-o', '-', str(target)],
                                input=sys.stdin.buffer.read())
after = hashlib.sha256(fixed).hexdigest()
if after != '9ad6a4732a05beb7bcb07a331a4908fefe597dce9eb2deb1dff8480188da07c7':
    raise RuntimeError('unexpected patched scheduler: ' + after)
compile(fixed, str(target), 'exec')
target.write_bytes(fixed)
print('GMS_ALIGN_APPLIED', before, after, flush=True)
