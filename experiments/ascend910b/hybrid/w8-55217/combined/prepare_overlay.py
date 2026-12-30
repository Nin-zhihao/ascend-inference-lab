"""Overlay the frozen W8 reuse layer without changing the pinned source tree."""
import ast
import difflib
import hashlib
from pathlib import Path
import sys


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f'frozen source anchor changed: {before!r}')
    return text.replace(before, after, 1)


def record(old, new, name, output):
    (output / name).write_text(new)
    patch = ''.join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                          fromfile='frozen/' + name, tofile='combined/' + name))
    (output / (name + '.patch')).write_text(patch)


def overlay(reuse, fused, runner, output):
    layer = reuse.read_text()
    new = replace_once(layer, 'from sglang.kernels.ops.moe.compact_page_in import compact_page_in\n', '''from sglang.kernels.ops.moe.compact_page_in import compact_page_in
from sglang.kernels.ops.moe.fused_page_in_w8 import fused_page_in
from .combined_forward import forward_mode
''')
    new = replace_once(new, '        self.banks=[]\n', '''        self.fused_decode = os.environ.get('STRATA_W8_FUSED_DECODE') == '1'
        self.gather_small = os.environ.get('STRATA_W8_GATHER_SMALL_PREFILL') == '1'
        if self.gather_small and not self.gather_prefill:
            raise ValueError('small prefill gather requires mapped banks')
        self.hybrid = None
        if os.environ.get('STRATA_W8_COMBINED_H1') == '1':
            if not (args.disable_cuda_graph and self.device_pager):
                raise ValueError('H1 requires eager model execution and device page ownership')
            from .combined_h1 import CombinedH1
            self.hybrid = CombinedH1(self, args.model_path)
        self.banks=[]
''')
    new = replace_once(new, '        if self.device_pager and 0<ids.numel()<=self.k:\n', '''        mode = forward_mode.get()
        decode = mode is None or mode.is_decode()
        if self.hybrid is not None and mode is not None and mode.is_decode() and 0 < len(x) <= 16:
            return self.hybrid.run(x, ids, weights)
        if self.device_pager and 0<ids.numel()<=self.k and (decode or not self.gather_small):
''')
    new = replace_once(new, '            compact_page_in(self.hosts,self.slots,self.widths,self.src,self.dst,self.cnt,layout=self.layout)\n            return native', '''            page_in = fused_page_in if self.fused_decode and decode else compact_page_in
            page_in(self.hosts,self.slots,self.widths,self.src,self.dst,self.cnt,layout=self.layout)
            return native''')
    new = replace_once(new, '''            lease=self.ctl.acquire(distinct,copy,torch.npu.synchronize);self.ctl.validate(lease)
            remap=torch.tensor([lease[e][0] for e in flat],dtype=torch.int32,device=x.device).view_as(ids)
''', '''            if self.gather_small:
                owner = {expert: slot for slot, expert in enumerate(distinct)}
                count = len(distinct)
                self.src[:count].copy_(torch.tensor(distinct, dtype=torch.int32, device='cpu'))
                self.dst[:count].copy_(torch.arange(count, dtype=torch.int32, device='cpu'))
                self.cnt.fill_(count)
                compact_page_in(self.hosts, self.slots, self.widths, self.src, self.dst,
                                self.cnt, layout=self.layout)
                misses = count
                admitted[:count] = distinct
                mapped = [owner[e] for e in flat]
            else:
                lease=self.ctl.acquire(distinct,copy,torch.npu.synchronize);self.ctl.validate(lease)
                mapped = [lease[e][0] for e in flat]
            remap=torch.tensor(mapped,dtype=torch.int32,device=x.device).view_as(ids)
''')
    new = replace_once(new, "        if self.layer==0 and (self.calls<=10 or self.calls%64==0):print(f'STRATA_FORWARD", "        if self.layer==4 and (self.calls<=4 or self.calls%256==0):print(f'STRATA_FORWARD")
    new = replace_once(new, '        self.calls+=1\n', '''        self.calls+=1
        phase = 'reuse' if prior is not None and len(distinct) > self.k else ('small_gather' if self.gather_small else 'wave')
''')
    new = replace_once(new, 'STRATA_FORWARD layer=0 call={self.calls}', 'STRATA_FORWARD layer={self.layer} phase={phase} call={self.calls}')
    record(layer, new, 'w8_paged_layer.py', output)
    old = runner.read_text()
    new = replace_once(old, '        with ctx_mgr:\n            mode_check = (', '''        from sglang.srt.hardware_backend.npu.moe.combined_forward import observe_forward

        with ctx_mgr, observe_forward(forward_batch.forward_mode):
            mode_check = (''')
    record(old, new, 'model_runner.py', output)
    raw = fused.read_text()
    header = '@@ -0,0 +1,37 @@\n'
    code = raw.split(header, 1)[1].split('\n-- \n', 1)[0]
    lines = code.splitlines()
    if len(lines) != 37 or any(not line.startswith('+') for line in lines):
        raise ValueError('unexpected fused primitive patch')
    (output / 'fused_page_in_w8.py').write_text('\n'.join(line[1:] for line in lines) + '\n')
    for path in sorted(output.glob('*.py')):
        ast.parse(path.read_text(), str(path), feature_version=(3, 11))
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


if __name__ == '__main__':
    overlay(*(Path(arg) for arg in sys.argv[1:]))
