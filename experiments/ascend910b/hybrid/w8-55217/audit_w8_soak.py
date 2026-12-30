"""Evaluate the inherited 10-minute allocator plateau and transport limits for G5."""
import json,re,sys
from pathlib import Path


def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(v) for v in p.read_text().splitlines()]
def memory_pressure(samples,start,end):
    """Use a conservative time bound, bracketing each low interval by adjacent samples."""
    times=[r['time'] for r in samples];assert times and all(x<y for x,y in zip(times,times[1:]))
    assert start<=times[0]<=start+10 and end-10<=times[-1]<=end
    assert max([0]+[y-x for x,y in zip(times,times[1:])])<=10,'host memory samples incomplete'
    worst=0.;low=None;last=start
    for r in samples:
        if r['host_available_kib']<16*2**20:
            if low is None:low=last
        elif low is not None:
            worst=max(worst,r['time']-low);low=None
        last=r['time']
    if low is not None:worst=max(worst,end-low)
    return dict(min_gib=min(r['host_available_kib'] for r in samples)/2**20,max_low_interval_upper_s=worst,samples=len(samples),passed=worst<60)

def audit(r):
    cfg=read(r/'container-poststop.json')[0];before=read(r/'container.json')[0];assert cfg['Id']==before['Id'] and cfg['Image']=='sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810' and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30
    assert not cfg['State']['Running'] and not cfg['State']['OOMKilled'] and 'No running processes found in NPU 0' in (r/'npu-after.txt').read_text();assert 'STRATA_W8_PAGED_SLOTS=128' in cfg['Config']['Env']
    window=read(r/'soak-window.json');a,b=window['start'],window['end'];rr=lines(r/'soak-requests.jsonl');assert len(rr)==window['requests']>=1000 and [v['seq'] for v in rr]==list(range(len(rr))) and all(v['ok'] and v['received']==32 and len(v['ids_sha256'])==64 for v in rr) and b-a>=3600
    allocations=[v for v in lines(r/'stability-allocator.jsonl') if a<=v['epoch']<=b];first=[v for v in allocations if v['epoch']<a+600];later=[v for v in allocations if v['epoch']>=a+600];assert first and later and first[0]['epoch']-a<180 and a+600-first[-1]['epoch']<180 and b-later[-1]['epoch']<180
    assert max(y['epoch']-x['epoch'] for x,y in zip(allocations,allocations[1:]))<180
    assert window['rounds']*12==len(rr) and all(v['target_concurrency']==(8 if i%24<8 else 16) for i,v in enumerate(rr))
    growth={}
    for key in ('peak_reserved','peak_pinned'):
        plateau=max(v[key] for v in first);peak=max(v[key] for v in later);limit=max(2**30,.05*plateau);growth[key]=dict(plateau=plateau,later_peak=peak,limit=limit,passed=peak<=plateau+limit)
    assert growth['peak_pinned']['plateau']>=8*2**20
    cg=[v for v in lines(r/'cgroup.jsonl') if a<=v['time']<=b];assert cg and not any(v['memory.swap.current'] for v in cg)
    log=(r/'server.log').read_text(errors='replace');assert len(set(re.findall(r'STRATA_STORE layer=(\d+) slots=128 .*?backend=acl_sync_mmap',log)))==40
    workload_log=(r/'stability-window.log').read_text(errors='replace');sizes=[int(s) for s in re.findall(r'Decode batch, #running-req: (\d+)',workload_log)];assert {8,16}<=set(sizes)
    errors=[line[:300] for line in log.splitlines() if re.search(r'Traceback \(most recent call last\)|RuntimeError:|OutOfMemoryError|device task abort|aicore error|AICORE_EXCEPTION',line,re.I)]
    pressure=memory_pressure(cg,a,b);return dict(image=cfg['Image'],requests=len(rr),seconds=b-a,observed_decode_rows=sorted(set(sizes)),cgroup_peak=max(v['memory.peak'] for v in cg),host_available=pressure,allocator_growth=growth,log_errors=errors,soak_pass=all(v['passed'] for v in growth.values()) and pressure['passed'] and not errors,scope='128-slot synchronous eager P; G5 soak and shutdown only. G0/G1 and separately evidenced baseline recreation retain their own scopes.')
if __name__=='__main__':
    result=audit(Path(sys.argv[1]));print(json.dumps(result,indent=2));sys.exit(0 if result['soak_pass'] else 1)
