from pathlib import Path
from shutil import copyfile
p=Path('sglang/python/sglang/srt/hardware_backend/npu/moe/w8_paged_layer.py')
s=p.read_text()
def replace(old,new):
    global s
    if s.count(old)!=1:raise ValueError(old)
    s=s.replace(old,new)
replace('        self.keep_prefill=', '''        self.bulk_prefill = os.environ.get('STRATA_W8_REGISTERED_WAVE','0') == '1'
        if self.bulk_prefill and not self.device_pager:
            raise ValueError('registered prefill waves require mapped banks')
        self.keep_prefill=''')
replace('                for e in active:\n                    for j in range(6):copy(j,e,e-lo)', '''                if self.bulk_prefill:
                    from .w8_registered_wave import copy_wave
                    copy_wave(self.banks,self.fields,active,lo,self.k)
                    misses += len(active)
                    if admitted is not None:
                        for expert in active:
                            admitted[expert-lo] = expert
                else:
                    for e in active:
                        for j in range(6):copy(j,e,e-lo)''')
p.write_text(s);copyfile('w8_registered_wave.py',p.with_name('w8_registered_wave.py'))
