"""Compare three physical W8 transfer methods with one frozen C8 native consumer."""

import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch_npu
from handoff_device_probe import layer, native, paging
from profile_registered_service import union
from sglang.kernels.ops.moe.compact_page_in import compact_page_in


ARMS = ('acl_sync', 'acl_registered_async', 'triton_mapped_gather')
RESULT = Path('/results')


def memory():
    text = Path('/proc/self/status').read_text()
    return {k: int(re.search(rf'^{k}:\s+(\d+) kB', text, re.M)[1]) * 1024
            for k in ('VmRSS', 'VmHWM', 'VmLck')}


def hardware_times(path, submit_label, backend):
    data = json.loads(path.read_bytes())
    events = data['traceEvents'] if isinstance(data, dict) else data
    processes = {e['pid']:e.get('args',{}).get('name','') for e in events
                 if e.get('ph')=='M' and e.get('name')=='process_name'}
    lanes = {p for p,n in processes.items() if re.search('Ascend Hardware|Device Tasks|Stream Tasks',n,re.I)}
    markers = [e for e in events if e.get('ph')=='X' and e.get('name')==submit_label]
    assert len(markers)==1
    begin=float(markers[0]['ts']); end=begin+float(markers[0]['dur'])
    # MEMCPY_ASYNC is also emitted for native GMM framework copies. Attribute only
    # work correlated with an ACL API call in the transfer-only host annotation.
    api_calls = [e for e in events if e.get('ph')=='X' and processes.get(e['pid'])=='CANN'
                 and e.get('name') in ('AscendCL@aclrtMemcpy','AscendCL@aclrtMemcpyAsync')
                 and begin<=float(e['ts'])<=end]
    copy_ids = {e['args']['connection_id'] for e in api_calls if 'connection_id' in e.get('args',{})}
    copy, consumer = [], []
    names = Counter()
    generic_dma = 0
    for e in events:
        if e.get('pid') not in lanes or e.get('ph') != 'X' or not e.get('dur'):
            continue
        name = e['name']
        names[name] += 1
        span = (float(e['ts']), float(e['ts']) + float(e['dur']))
        verified_acl = backend != 'triton_mapped_gather' and 'memcpy' in name.lower() and (
            e.get('args',{}).get('connection_id') in copy_ids or re.search(r'h2d|host.to.device',name,re.I))
        verified_gather = backend == 'triton_mapped_gather' and re.search(r'(?:^|_)rows(?:_|$)', name)
        if 'memcpy' in name.lower() and not verified_acl:
            generic_dma += 1
        if verified_acl or verified_gather:
            copy.append(span)
        elif re.search('grouped.*matmul|moe.*routing|swiglu', name, re.I):
            consumer.append(span)
    ok = bool(copy and consumer)
    return dict(device_names=names, attributed_host_acl_calls=len(api_calls), unassigned_dma_events=generic_dma, identified=ok,
                copy_active_us=union(copy) if copy else None,
                consumer_active_us=union(consumer) if consumer else None,
                overlap_us=union(copy) + union(consumer) - union(copy + consumer) if ok else None)


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    f = Path('/probe/route-fixtures-base.aybRML/tune-c8.l00.s001.pt')
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    assert digest == 'b73ec91e8e0e17eb473ed6d64028033cad5816a360f3e8bad279f2829586591e'
    fixture = torch.load(f, weights_only=True)
    obj, full = layer(0)
    try:
        ids = fixture['ids'].int()
        selected, inverse = torch.unique(ids.reshape(-1), sorted=True, return_inverse=True)
        experts = selected.tolist()
        src = selected.int().npu()
        dst = torch.arange(len(experts), dtype=torch.int32, device='npu')
        count = torch.tensor([len(experts)], dtype=torch.int32, device='npu')
        remap = inverse.reshape_as(ids).int().npu()
        x = fixture['x'].npu()
        w = fixture['weights'].npu()
        oracle = native(x, ids.npu(), w, full)
        assert torch.allclose(oracle.cpu(), fixture['output'], atol=.01, rtol=.01)
        widths = [paging.npu_row_nbytes(field) for field in obj.fields]
        assert sum(widths) == 3164160 and all(bank.registered for bank in obj.banks)
        wrong = next(i for i in range(256) if i not in experts)
        stream = torch.npu.current_stream()

        def poison():
            for v in range(len(experts)):
                for field, bank in zip(obj.fields, obj.host):
                    paging.npu_copy_storage_h2d(field, bank[wrong:wrong+1], slot_offset=v, non_blocking=True)
            stream.synchronize()

        def transfer(arm):
            if arm == 'triton_mapped_gather':
                compact_page_in(obj.hosts, obj.slots, obj.widths, src, dst, count, layout=obj.layout)
            else:
                for v, expert in enumerate(experts):
                    for field, bank in zip(obj.fields, obj.host):
                        paging.npu_copy_storage_h2d(field, bank[expert:expert+1], slot_offset=v,
                                                    non_blocking=arm == 'acl_registered_async')

        def verify():
            for field, bank, width in zip(obj.fields, obj.host, widths):
                copied = torch.empty((len(experts), width), dtype=torch.uint8, pin_memory=True)
                paging.npu_copy_storage_d2h(copied, field, num_rows=len(experts))
                assert torch.equal(copied, bank[experts])

        def consumer():
            return native(x, remap, w, obj.fields)

        rng = random.Random(389)
        with (RESULT/'samples.jsonl').open('x', buffering=1) as out:
            for rep in range(110):
                order = list(ARMS)
                rng.shuffle(order)
                for arm in order:
                    if rep in (0, 109):
                        poison()
                    stream.synchronize()
                    start = time.perf_counter_ns()
                    transfer(arm)
                    submitted = time.perf_counter_ns()
                    # Explicit consumer fence: measures remaining host wait separately.
                    stream.synchronize()
                    ready = time.perf_counter_ns()
                    y = consumer()
                    stream.synchronize()
                    end = time.perf_counter_ns()
                    assert torch.equal(y, oracle)
                    if rep in (0, 109):
                        verify()
                    if rep >= 10:
                        print(json.dumps(dict(rep=rep-10, backend=arm, submit_us=(submitted-start)/1000,
                                              consumer_fence_wait_us=(ready-submitted)/1000,
                                              consumer_us=(end-ready)/1000, rss=memory())), file=out)
        measured = {}
        for arm in ARMS:
            poison()
            config=torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1)
            pr = torch_npu.profiler.profile(experimental_config=config,activities=[torch_npu.profiler.ProfilerActivity.CPU,
                                                        torch_npu.profiler.ProfilerActivity.NPU])
            pr.start()
            with torch.profiler.record_function(arm):
                with torch.profiler.record_function(arm+"_submit_rows"):
                    transfer(arm)
                # The actual dependent native consumer is submitted on the same stream without a host fence.
                y = consumer()
                stream.synchronize()
            pr.stop()
            path = RESULT/f'{arm}.trace.json'
            pr.export_chrome_trace(str(path))
            assert torch.equal(y, oracle)
            verify()
            measured[arm] = dict(trace_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 submit_count=6 if arm == 'triton_mapped_gather' else len(experts)*6,
                                 **hardware_times(path,arm+"_submit_rows",arm))
        (RESULT/'result.json').write_text(json.dumps(dict(fixture_sha=digest, experts=experts, rows=8,
            field_bytes=widths, submitted_payload_bytes=sum(widths)*len(experts), results=measured,
            scope='Cold start, all distinct routed experts re-submitted for every sample. Physical six-field payload per step, excluding bus protocol overhead. Identical registered banks, fixed source/destination indices; planning excluded. Timing uses a host consumer fence, trace uses native stream dependency. Per-arm RSS includes common full oracle.'), indent=2))
    finally:
        torch.npu.synchronize()
        obj.host.clear()
        for bank in reversed(obj.banks):
            bank.close()


if __name__ == '__main__':
    main()
