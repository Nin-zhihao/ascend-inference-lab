"""Trace calibrated H0/H1/H2 and measure actual overlap of CPU integer projections with hot NPU GMMs."""
import gzip
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch


def merged(spans):
    out=[]
    for a,b in sorted(spans):
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out


def duration(spans):return sum(b-a for a,b in merged(spans))


def overlap(a,b):return sum(max(0,min(y,v)-max(x,u)) for x,y in merged(a) for u,v in merged(b))


def transfer_attribution(events, lanes, lo, hi):
    """Join the host's named direction to an actual hardware DMA by both ends of a profiler flow."""
    from collections import defaultdict
    directions = {'acl_memcpy_device_to_host': 'd2h', 'acl_memcpy_host_to_device': 'h2d'}
    origins, finishes, copies = defaultdict(set), defaultdict(set), {}
    device = lambda e: (e['pid'], e['tid'], str(e['ts']))
    named = defaultdict(set)
    for e in events:
        if 'ts' not in e or not lo <= float(e['ts']) <= hi:
            continue
        if e.get('ph') == 'X' and lanes.get(e['pid']) == 'Python' and e['name'] in directions:
            named[device(e)].add(directions[e['name']])
        if e.get('ph') == 'X' and lanes.get(e['pid']) == 'Ascend Hardware' and 'MEMCPY' in e['name']:
            a = float(e['ts']); b = a + float(e['dur'])
            if a < b <= hi:
                copies[device(e)] = (a, b)
        if e.get('cat') == 'async_npu' and e.get('ph') in ('s', 'f'):
            (origins if e['ph'] == 's' else finishes)[e['id']].add(device(e))
    assigned = defaultdict(set)
    for flow, origins_for_flow in origins.items():
        for origin in origins_for_flow:
            for end in finishes[flow]:
                if end in copies:
                    assigned[end].update(named.get(origin, ()))
    spans = defaultdict(list)
    for key, span in copies.items():
        tags = assigned[key]
        spans[next(iter(tags)) if len(tags) == 1 else 'unassigned'].append(span)
    return {k: dict(tasks=len(spans[k]), active_us=duration(spans[k])) for k in ('d2h', 'h2d', 'unassigned')}


def analyze(document,events,anchor,mode,clock_offset_us=0):
    es=document if isinstance(document,list) else document['traceEvents']
    lanes={e['pid']:e['args']['name'] for e in es if e.get('ph')=='M' and e['name']=='process_name'}
    marker,=[e for e in es if e.get('ph')=='X' and e['name']=='strata_joint_'+mode];lo=float(marker['ts']);hi=lo+float(marker['dur'])
    # Epoch clock used by CPU workers must agree with the PyTorch marker to
    # within the measured entry/exit brackets; otherwise report clock failure.
    before,inside,leaving,after=[n/1000+clock_offset_us for n in anchor];tol=10
    assert before-tol<=lo<=inside+tol and leaving-tol<=hi<=after+tol,(lo,hi,anchor)
    cpu=lambda kind:[(r['start_ns']/1000+clock_offset_us,r['end_ns']/1000+clock_offset_us) for r in events if r['kind']==kind]
    dev={};actual=[]
    for e in es:
        if e.get('ph')!='X' or lanes.get(e['pid'])!='Ascend Hardware':continue
        a=float(e['ts']);b=a+float(e['dur']); name=e['name']
        if a<lo or b>hi or b<=a:continue
        if 'GroupedMatmul' in name:key='gmm'
        elif 'MoeInitRouting' in name or 'Swiglu' in name or 'MoeFinalize' in name:key='other_moe'
        elif 'MEMCPY' in name:key='dma_unspecified'
        else:continue
        dev.setdefault(key,[]).append((a,b));actual.append(dict(name=name,start_us=a,end_us=b,stream=e['tid']))
    assert len(dev.get('gmm',[]))==2 and cpu('cpu_run') and cpu('vnni');vnni=cpu('vnni');run=cpu('cpu_run');gmm=dev['gmm'];intersection=overlap(vnni,gmm)
    finalize=[(e['start_us'],e['end_us']) for e in actual if 'MoeFinalize' in e['name']]
    directional=transfer_attribution(es,lanes,lo,hi)
    if mode=='H0':assert intersection==0,'serialized control recorded overlapping integer work'
    return dict(mode=mode,host_interval_us=hi-lo,cpu_cold_envelope_us=duration(run),cpu_integer_projection_union_us=duration(vnni),npu_gmm_union_us=duration(gmm),integer_gmm_overlap_us=intersection,whole_cold_envelope_gmm_overlap_us=overlap(run,gmm),fraction_of_gmm_overlapped_by_integer_work=intersection/duration(gmm),dma_by_direction=directional,npu_finalize_us=duration(finalize),consumer_future_result_us=duration(cpu('consumer_future_wait')),dma_unspecified_union_us=duration(dev.get('dma_unspecified',[])),clock_brackets_ns=anchor,cpu_events=events,device_events=actual)


def capture(layer,restore,job,x,top,expected,root):
    import torch,torch_npu
    from concurrent.futures import Future
    cpu=layer.cpu; records=[]
    for mode in ('H0','H1','H2'):
        layer.return_mode=mode;restore();layer(x,top);torch.npu.synchronize()
        events=[]
        def wrap(fn,kind):
            def call(*args,**kwargs):
                start=time.time_ns()
                try:return fn(*args,**kwargs)
                finally:events.append(dict(kind=kind,start_ns=start,end_ns=time.time_ns(),tid=threading.get_native_id()))
            return call
        caller=threading.get_native_id();original_result=Future.result
        waited=wrap(original_result,'consumer_future_wait')
        def timed_result(future,*args,**kwargs):
            call=waited if threading.get_native_id()==caller else original_result
            return call(future,*args,**kwargs)
        restore();directory=root/f'trace-c{job["rows"]}-{mode}';directory.mkdir();dest=directory/'profiler.json';anchor=[]
        with patch.object(cpu,'run',wrap(cpu.run,'cpu_run')),patch.object(cpu,'fn',wrap(cpu.fn,'vnni')),patch.object(Future,'result',timed_result):
            prof=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU]);prof.start();torch.npu.synchronize();anchor.append(time.time_ns())
            with torch.profiler.record_function('strata_joint_'+mode):
                anchor.append(time.time_ns());y=layer(x,top);torch.npu.synchronize();anchor.append(time.time_ns())
            anchor.append(time.time_ns());prof.stop();prof.export_chrome_trace(str(dest))
        assert torch.allclose(y,expected,atol=.01,rtol=.01) and len([r for r in events if r['kind']=='vnni'])==2*job['unique_cold'];raw=dest.read_bytes();(directory/'trace.json.gz').write_bytes(gzip.compress(raw));(directory/'cpu.json').write_text(json.dumps(dict(events=events,anchor_ns=anchor)))
        summary=analyze(json.loads(raw),events,anchor,mode);summary.update(fixture=job['fixture_sha'],trace_sha256=hashlib.sha256(raw).hexdigest());(directory/'summary.json').write_text(json.dumps(summary,indent=2));records.append(summary)
    return records
