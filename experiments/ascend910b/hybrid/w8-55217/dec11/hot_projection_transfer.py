"""Trace the actual H1 tensor transfers after projection timing; leave measured calls untouched."""
import gzip
import hashlib
import json
from pathlib import Path


class CpuStages:
    """Record host stages and enqueue-to-start on the real four-worker executor."""
    def __init__(self, executor):
        from contextlib import ExitStack
        self.executor=executor
        self.stack=ExitStack()
        self.stages=[]
        self.queue=[]

    def __enter__(self):
        import threading
        import time
        from unittest.mock import patch
        def timed(fn, name):
            def call(*args,**kwargs):
                a=time.time_ns()
                try:return fn(*args,**kwargs)
                finally:self.stages.append(dict(stage=name,tid=threading.get_native_id(),start_ns=a,end_ns=time.time_ns()))
            return call
        def watch(obj,attr):
            self.stack.enter_context(patch.object(obj,attr,timed(getattr(obj,attr),attr)))
        cpu=self.executor
        for attr in ('run','input_quant','get','fn','native_swiglu'):
            assert callable(getattr(cpu,attr));watch(cpu,attr)
        submit=cpu.pool.submit
        def enqueue(fn,*args,**kwargs):
            sent=time.time_ns(); idx=len(self.queue); meta=dict(ordinal=idx,enqueue_ns=sent);self.queue.append(meta)
            def execute():
                meta.update(begin_ns=time.time_ns(),tid=threading.get_native_id())
                try:return fn(*args,**kwargs)
                finally:meta['end_ns']=time.time_ns()
            return submit(execute)
        self.stack.enter_context(patch.object(cpu.pool,'submit',enqueue))
        return self

    def __exit__(self,*args):return self.stack.__exit__(*args)


def profile(layer, restore, fixture, directory):
    import torch
    import torch_npu
    from torch.utils._python_dispatch import TorchDispatchMode
    job,x,top,expected = fixture
    copies=[]
    class CopyMarkers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw=kwargs or {}; source=destination=None
            if func is torch.ops.aten._to_copy.default and kw.get('device') is not None:
                source=args[0]; destination=torch.device(kw['device'])
            elif func is torch.ops.aten.copy_.default:
                source=args[1]; destination=args[0].device
            if source is None or 'cpu' not in (source.device.type,destination.type) or source.device.type==destination.type:
                return func(*args,**kw)
            direction='d2h' if destination.type=='cpu' else 'h2d'
            n=len(copies); label=f'strata_h1_transfer_{n}_{direction}'
            copies.append(dict(label=label,direction=direction,shape=list(source.shape),source_dtype=str(source.dtype),source_bytes=source.numel()*source.element_size()))
            with torch.profiler.record_function(label):
                return func(*args,**kw)
    directory.mkdir();layer.hot_mode='compact'; restore(); torch.npu.synchronize()
    cfg=torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1)
    pr=torch_npu.profiler.profile(activities=[torch_npu.profiler.ProfilerActivity.CPU,torch_npu.profiler.ProfilerActivity.NPU],experimental_config=cfg)
    pr.start()
    with CpuStages(layer.cpu) as stages, CopyMarkers(): actual=layer(x,top)
    torch.npu.synchronize();pr.stop();dest=directory/'chrome.json';pr.export_chrome_trace(str(dest))
    assert torch.allclose(actual,expected,rtol=.01,atol=.01)
    raw=dest.read_bytes();(directory/'trace.json.gz').write_bytes(gzip.compress(raw));doc=json.loads(raw);es=doc if isinstance(doc,list) else doc['traceEvents']
    for item in copies:
        e,=[e for e in es if e.get('ph')=='X' and e['name']==item['label']]; item.update(host_marker_us=float(e['dur']),host_start_us=float(e['ts']))
    assert len(stages.queue)==job['unique_cold'] and all(t['enqueue_ns']<=t['begin_ns']<=t['end_ns'] for t in stages.queue)
    assert sum(t['stage']=='fn' for t in stages.stages)==2*job['unique_cold']
    (directory/'cpu-stages.json').write_text(json.dumps(dict(stages=stages.stages,queue=stages.queue),indent=2))
    out=dict(rows=job['rows'],fixture=job['fixture_sha'],copies=copies,trace_sha=hashlib.sha256(raw).hexdigest(),scope='Level1 diagnostic of actual H1 cross-device aten calls on the calling thread. Bytes describe source tensors. Host annotations include framework wait and do not measure DMA duration.')
    (directory/'copies.json').write_text(json.dumps(out,indent=2))
    assert {q['direction'] for q in copies}=={'d2h','h2d'},'missing actual directional transfer annotations'
