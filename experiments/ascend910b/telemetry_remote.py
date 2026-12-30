"""Bounded evidence collector for only the named experimental Docker container.

Run with sudo on the host. It never reads command lines or environments.
The driver CLI sampling interval and duration are measured, not assumed.
"""
import argparse
import ctypes
import datetime
import json
import pathlib
import re
import subprocess
import time

CONTAINER='strata-910b-e0-20261116'
CARD_ID=3
CHIP_ID=0


class HBMInfo(ctypes.Structure):
    _fields_=[('memory_size',ctypes.c_ulonglong),('freq',ctypes.c_uint),
              ('memory_usage',ctypes.c_ulonglong),('temp',ctypes.c_int),
              ('bandwidth_util_rate',ctypes.c_uint)]


def open_dcmi():
    lib=ctypes.CDLL('/usr/local/dcmi/libdcmi.so')
    lib.dcmi_init.argtypes=[];lib.dcmi_init.restype=ctypes.c_int
    lib.dcmi_get_device_hbm_info.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.POINTER(HBMInfo)]
    lib.dcmi_get_device_hbm_info.restype=ctypes.c_int
    if lib.dcmi_init()!=0:raise RuntimeError('dcmi_init failed')
    return lib


def host_memory():
    return {key:int(value.split()[0])*1024 for key,value in
            (line.split(':',1) for line in pathlib.Path('/proc/meminfo').read_text().splitlines())
            if key in ('MemAvailable','MemFree','SwapTotal','SwapFree')}


def processes():
    result=subprocess.run(['docker','top',CONTAINER,'-eo','pid,comm'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if result.returncode: return []
    rows=[]
    for line in result.stdout.decode().splitlines()[1:]:
        parts=line.split(maxsplit=1)
        if len(parts)!=2:continue
        pid=int(parts[0]);fields={}
        details=pathlib.Path('/proc')/str(pid)
        try:
            for text in (details/'status').read_text().splitlines():
                if text.startswith(('VmRSS:','VmLck:','VmSwap:')):
                    key,value=text.split(':',1);fields[key]=int(value.split()[0])*1024
            for text in (details/'smaps_rollup').read_text().splitlines():
                if text.startswith('Pss:'):fields['Pss']=int(text.split()[1])*1024
        except (PermissionError,FileNotFoundError,ProcessLookupError):
            fields['proc_disappeared_or_unreadable']=True
        rows.append({'pid':pid,'comm':parts[1],**fields})
    return rows


def snapshot(index, dcmi):
    start=time.monotonic()
    if dcmi is not None:
        value=HBMInfo()
        ret=dcmi.dcmi_get_device_hbm_info(CARD_ID,CHIP_ID,ctypes.byref(value))
        if ret!=0:raise RuntimeError('dcmi_get_device_hbm_info failed: '+str(ret))
        assert value.memory_size==65536 and 0<=value.memory_usage<=value.memory_size
        return {'index':index,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'start_monotonic':start,
                'driver_end_monotonic':time.monotonic(),'source':'dcmi','dcmi':{name:getattr(value,name) for name,_ in value._fields_},
                'hbm_used_bytes':value.memory_usage*1024**2,'host':host_memory(),'processes':processes()}
    result=subprocess.run(['npu-smi','info'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    text=result.stdout.decode(errors='replace')
    matches=[re.findall(r'(\d+)\s*/\s*(\d+)',line) for line in text.splitlines() if '0000:03:00.0' in line]
    hbm=None
    if matches and matches[0]:hbm=int(matches[0][-1][0])*1024**2
    return {'index':index,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'start_monotonic':start,
            'driver_end_monotonic':time.monotonic(),'source':'npu-smi','npu_smi_exit':result.returncode,'driver_raw':text,
            'hbm_used_bytes':hbm,'host':host_memory(),'processes':processes()}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=pathlib.Path)
    parser.add_argument('--duration',type=float,default=60.);parser.add_argument('--interval',type=float,default=.5)
    parser.add_argument('--backend',choices=('dcmi','npu-smi'),default='dcmi')
    args=parser.parse_args()
    assert not args.output.exists() and args.duration>0 and args.interval>0
    args.output.parent.mkdir(exist_ok=True)
    dcmi=open_dcmi() if args.backend=='dcmi' else None
    starts=[];count=0;finish=time.monotonic()+args.duration
    with args.output.open('x',encoding='utf-8') as stream:
        while time.monotonic()<finish:
            row=snapshot(count,dcmi);row['end_monotonic']=time.monotonic()
            starts.append(row['start_monotonic']);stream.write(json.dumps(row)+'\n');stream.flush();count+=1
            delay=args.interval-(time.monotonic()-row['start_monotonic'])
            if delay>0:time.sleep(delay)
    deltas=[b-a for a,b in zip(starts,starts[1:])]
    print(json.dumps({'samples':count,'backend':args.backend,'target_interval_s':args.interval,'mean_actual_interval_s':sum(deltas)/len(deltas) if deltas else None,
                      'max_actual_interval_s':max(deltas) if deltas else None,'sampling_peak_is_lower_bound':True}))
