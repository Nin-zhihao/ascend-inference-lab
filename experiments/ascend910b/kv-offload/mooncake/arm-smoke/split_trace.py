"""Install a serial A/B probe in the disposable container's scheduler only."""
import hashlib
from pathlib import Path
import subprocess
import sys


target = Path('/vllm-workspace/vllm-ascend/vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py')
source = target.read_bytes()
assert hashlib.sha256(source).hexdigest() == 'b152fab592743ca26cb45d01f6ad58299ff189c160d93d1335f2052b08622620'
fixed = subprocess.check_output(['patch', '--quiet', '--batch', '--fuzz=0', '-o', '-', str(target)],
                                input=sys.stdin.buffer.read())
compile(fixed, str(target), 'exec')
# Keep both implementations tied to the same unpatched vLLM function.
begin = fixed.index(b'@functools.wraps(')
end = fixed.index(b'current_parameters =')
trace = b'''
from pathlib import Path as _ProbePath
import json as _probe_json

_probe_base = Scheduler._mamba_block_aligned_split
_probe_fixed = _mamba_block_aligned_split

def _probe_split(self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
    pos = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
    if pos >= request.num_prompt_tokens:
        return _probe_base(self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
    label = _ProbePath('/tmp/focus-mode').read_text().strip()
    mode = label.split(':')[0]
    assert mode in ('base', 'align')
    fn = _probe_fixed if mode == 'align' else _probe_base
    size = fn(self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
    info = dict(label=label, request=request.request_id, pos=pos, total=request.num_prompt_tokens,
                budget=num_new_tokens, size=size, local=num_new_local_computed_tokens,
                external=num_external_computed_tokens, model=self.vllm_config.model_config.hf_config.model_type)
    print('SPLIT_TRACE ' + _probe_json.dumps(info), flush=True)
    return size

Scheduler._mamba_block_aligned_split = _probe_split
'''
instrumented = source + b'\n' + fixed[begin:end] + trace
compile(instrumented, str(target), 'exec')
Path('/tmp/focus-mode').write_text('base:init')
target.write_bytes(instrumented)
print('SPLIT_PATCH', hashlib.sha256(fixed).hexdigest(), flush=True)
