from pathlib import Path
from shutil import copyfile
folder=Path('sglang-cpu/python/sglang/srt/hardware_backend/npu/moe/strata_cpu');copyfile('w8_router_input.py',folder/'w8_router_input.py');p=folder/'cpu_executor.py';s=p.read_text();i=s.index('        self.store=');s=s[:i]+'''        from .w8_router_input import router_input_quant
        self.input_quant = router_input_quant if os.environ.get('STRATA_K_ROUTER_INPUT') == '1' else quant
'''+s[i:];a='q,sc=quant(x); routes=';assert s.count(a)==1;s=s.replace(a,'q,sc=self.input_quant(x); routes=');p.write_text(s)
