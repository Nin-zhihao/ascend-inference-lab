"""Separate copy submission cost from payload volume on the frozen screen/decode8 misses."""
import ctypes
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

import paged_w4_probe as native
from freeze_inputs import CASES, SPLITS, make_case
from slots import SynchronousExpertSlots


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    assert '910B' in torch.npu.get_device_name(0)
    torch.npu.config.allow_internal_format = True
    native.ACL = ctypes.CDLL('libascendcl.so').aclrtMemcpy
    native.ACL.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    method = native.NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
    raw = native.load_rows()
    slots = native.prepare({k: v[:112] for k, v in raw.items()}, method)
    host = native.physical_rows(native.prepare(raw, method), 256)
    f = make_case('decode8', 8, SPLITS['screen'], CASES.index(('decode8', 8)))
    frozen = json.loads(Path('/probe/single-layer-freeze.json').read_text())['cases']['screen/decode8']
    assert all(hashlib.sha256(v.tobytes()).hexdigest() == frozen[k]['sha256'] for k,v in f.items())
    state = SynchronousExpertSlots(112, 256)
    state.stage(f['slot_owner'].tolist(), lambda e,s: None)
    moves = []
    state.stage(list(dict.fromkeys(f['ids'].flatten().tolist())), lambda e,s: moves.append((e,s)))
    assert len(moves)==35
    runs = []
    for exp, slot in sorted(moves, key=lambda pair: pair[1]):
        if not runs or runs[-1][-1][1] + 1 != slot:
            runs.append([])
        runs[-1].append((exp,slot))
    # Prepack destination-contiguous runs once to isolate identical-byte DMA cost.
    spans = []
    singles = []
    for run in runs:
        idx = torch.tensor([e for e,_ in run])
        for k, t in host.items():
            width = t.shape[1]
            dst = getattr(slots,k).untyped_storage().data_ptr() + run[0][1]*width
            buf = t.index_select(0,idx)
            spans.append((dst,buf,idx,t))
            for j in range(len(run)):
                singles.append((dst+j*width,buf[j].data_ptr(),width))
    packed = [(dst,b.data_ptr(),b.numel()) for dst,b,_,_ in spans]
    original = [(getattr(slots,k).untyped_storage().data_ptr()+s*t.shape[1],t[e].data_ptr(),t.shape[1])
                for e,s in moves for k,t in host.items()]
    arms = {'original':original,'same_buffer_rows':singles,'contiguous_runs':packed,
            'pack_and_copy':packed,'small_payload':[(d,s,min(n,32)) for d,s,n in singles]}
    records=[]
    for rep in range(10):
        modes=list(arms); modes=modes[rep%len(modes):]+modes[:rep%len(modes)]
        for mode in modes:
            calls=arms[mode]; start=time.perf_counter_ns()
            if mode=='pack_and_copy':
                for _,buf,idx,t in spans:
                    torch.index_select(t,0,idx,out=buf)
            packed_at=time.perf_counter_ns()
            for dst,src,n in calls:
                native.physical_copy(dst,src,n,1)
            records.append(dict(mode=mode,rep=rep,ns=time.perf_counter_ns()-start,
                                pack_ns=packed_at-start,calls=len(calls),bytes=sum(n for _,_,n in calls)))
    for dst,src,n in packed:
        native.physical_copy(dst,src,n,1)
    check=native.physical_rows(slots,112)
    assert all(torch.equal(check[k][s],v[e]) for e,s in moves for k,v in host.items())
    print(json.dumps(dict(moves=moves,verified_fields=6,records=records,
        median_ms={m:statistics.median(r['ns'] for r in records if r['mode']==m and r['rep']>=2)/1e6 for m in arms})))


if __name__=='__main__':
    main()
