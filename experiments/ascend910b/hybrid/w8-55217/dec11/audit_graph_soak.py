"""Validate live graph dispatch, registration lifetimes, responses, and memory plateau for G5."""
import json
import re
import sys
from pathlib import Path
from collections import Counter
from audit_w8_soak import memory_pressure
from audit_g4_capacity import runtime_pools
from w8_service_cell import observed


def audit(run, reuse=False):
    def obj(name):return json.loads((run/name).read_bytes())
    def rows(name):return [json.loads(s) for s in (run/name).read_bytes().splitlines()]
    after=obj('container-poststop.json')[0];before=obj('container.json')[0]
    assert before['Id']==after['Id'] and after['Image']==('sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5' if reuse else 'sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc')
    assert not after['State']['Running'] and not after['State']['OOMKilled'] and after['HostConfig']['Memory']==after['HostConfig']['MemorySwap']==48*2**30
    assert 'No running processes found in NPU 0' in (run/'npu-after.txt').read_text()
    assert {'STRATA_W8_GATHER_WAVE=1','STRATA_W8_PUBLISH_PREFILL=1','STRATA_W8_DEVICE_PAGER=1','STRATA_W8_SLOT_PLAN_SHA256=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'}<=set(after['Config']['Env'])
    if reuse:assert 'STRATA_W8_REUSE_PREFILL=1' in after['Config']['Env']
    log=(run/'server.log').read_text(errors='replace');pools=runtime_pools(log);assert (pools['chunked_prefill_size'],pools['actual_total_tokens'],pools['mamba_slots'])==((16384 if reuse else 4096),517504,16)
    registry=re.findall(r'STRATA_STORE layer=(\d+) slots=(\d+) bytes=(\d+) backend=(\w+)',log);assert len(registry)==40 and len({l for l,_,_,_ in registry})==40 and sum(int(k) for _,k,_,_ in registry)==6400
    assert Counter(r[3] for r in registry)=={'native_full':4,'acl_mapped_device':36};registered=sum(int(r[2]) for r in registry);assert registered==36*256*3164160
    window=obj('soak-window.json');a,b=window['start'],window['end'];requests=rows('soak-requests.jsonl');assert b-a>=3600 and len(requests)==window['requests']==window['rounds']*12>=1000 and window['rounds']%2==0
    assert all(r['seq']==i and r['ok'] and r['received']==32 and re.fullmatch(r'[0-9a-f]{64}',r['ids_sha256']) and r['target_concurrency']==(8 if i%24<8 else 16) for i,r in enumerate(requests))
    shape=observed((run/'stability-window.log').read_text());assert {8,16}<=set(shape['decode_rows']) and shape['steps']==shape['graph_steps']
    alloc=[r for r in rows('stability-allocator.jsonl') if a<=r['epoch']<=b];assert alloc and alloc[0]['epoch']-a<180 and b-alloc[-1]['epoch']<180 and all(0<y['epoch']-x['epoch']<180 for x,y in zip(alloc,alloc[1:]))
    assert {'8','16'}<=set(alloc[-1]['actual_decode']) and {r['bank_bytes'] for r in alloc}=={registered} and len({r['bank_signature'] for r in alloc})==1
    before=[r for r in alloc if r['epoch']<a+600];later=[r for r in alloc if r['epoch']>=a+600];assert before and later and a+600-before[-1]['epoch']<180
    peak={}
    for k in ('peak_reserved','peak_pinned'):
        start=max(r[k] for r in before);end=max(r[k] for r in later);limit=max(2**30,.05*start);peak[k]=dict(first_10m=start,later=end,allowed_growth=limit,passed=end<=start+limit)
    cgroup=[r for r in rows('cgroup.jsonl') if a<=r['time']<=b];assert cgroup and not any(r['memory.swap.current'] for r in cgroup);pressure=memory_pressure(cgroup,a,b)
    errors=[l[:240] for l in log.splitlines() if re.search(r'Traceback \(most recent call last\)|RuntimeError:|OutOfMemoryError|device task abort|aicore error|AICORE_EXCEPTION',l,re.I)]
    return dict(reuse_prefill=reuse,requests=len(requests),seconds=b-a,pools=pools,observed=shape,registered_bank_bytes=registered,allocator=peak,host_available=pressure,cgroup_peak=max(r['memory.peak'] for r in cgroup),errors=errors,passed=pressure['passed'] and all(x['passed'] for x in peak.values()) and not errors,scope='Frozen 6400-slot graph gather, 1024 input/32 output, C8/C16 alternating, 24 warm-up requests excluded. PyTorch pinned stats exclude directly ACL-registered banks; both were measured.')


if __name__=='__main__':
    v=audit(Path(sys.argv[1]));print(json.dumps(v,indent=2));sys.exit(0 if v['passed'] else 1)
