"""Validate the installed DCMI read-only HBM ABI against npu-smi on card 3."""
import ctypes
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import time


class HBM(ctypes.Structure):
    _fields_=[('memory_size',ctypes.c_ulonglong),('freq',ctypes.c_uint),
              ('memory_usage',ctypes.c_ulonglong),('temp',ctypes.c_int),
              ('bandwidth_util_rate',ctypes.c_uint)]


root=pathlib.Path('/usr/local/dcmi')
lib=ctypes.CDLL(str(root/'libdcmi.so'))
lib.dcmi_init.argtypes=[];lib.dcmi_init.restype=ctypes.c_int
lib.dcmi_get_device_hbm_info.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.POINTER(HBM)]
lib.dcmi_get_device_hbm_info.restype=ctypes.c_int
assert lib.dcmi_init()==0
calls=[]; rows=[]
for index in range(16):
    value=HBM();begin=time.monotonic()
    ret=lib.dcmi_get_device_hbm_info(3,0,ctypes.byref(value))
    calls.append(time.monotonic()-begin)
    assert ret==0
    rows.append({'size':value.memory_size,'usage':value.memory_usage,'temp':value.temp,'bandwidth_util_rate':value.bandwidth_util_rate})
    time.sleep(.05)
cli=subprocess.check_output(['npu-smi','info']).decode(errors='replace')
row=next(line for line in cli.splitlines() if '0000:03:00.0' in line)
hbm_usage,hbm_capacity=map(int,re.findall(r'(\d+)\s*/\s*(\d+)',row)[-1])
result={'count':len(rows),'driver_header_sha256':hashlib.sha256((root/'dcmi_interface_api.h').read_bytes()).hexdigest(),
        'last':rows[-1],'duration_mean_s':statistics.mean(calls),'duration_max_s':max(calls),
        'npu_smi_hbm_used_mib':hbm_usage,'npu_smi_hbm_capacity_mib':hbm_capacity,'npu_smi_raw':row,
        'usage_same_unit_as_cli':abs(rows[-1]['usage']-hbm_usage)<512 and rows[-1]['size']==hbm_capacity}
print(json.dumps(result))
