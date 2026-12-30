"""Compare a whole-service transfer change with identical committed workloads and native slots."""
import collections,hashlib,json,re,sys
from pathlib import Path
from profile_c8_stream import compare

def audit(a,b):
    report=compare(a,b);configs=[json.loads((x/'container.json').read_bytes())[0] for x in (a,b)];imgs=['sha256:641282f6f59f466497378aea1c640f54e5973b98afb1dbb9115107c9e627928e','sha256:c0e3fb4bc383af48ac4b264016e0f97423b33d71b9accd9d8586f5b4bf4fb8a5'];assert [c['Image'] for c in configs]==imgs;plans=[];desc=[]
    for i,(p,c) in enumerate(zip((a,b),configs)):
        env=dict(k.split('=',1) for k in c['Config']['Env'] if '=' in k);assert env['STRATA_W8_DEVICE_PAGER']==env['STRATA_W8_PUBLISH_PREFILL']=='1';assert env.get('STRATA_W8_REGISTERED_WAVE','0')==str(i);assert env['STRATA_W8_PAGED_SLOTS']=='160';assert env['STRATA_W8_SLOT_PLAN_SHA256']=='5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f';mounts={m['Destination']:(m['Source'],m['RW']) for m in c['Mounts']};assert not mounts['/model'][1] and not mounts['/strata-slot-plan.json'][1];plans.append((mounts['/model'],mounts['/strata-slot-plan.json']));log=(p/'server-window.log').read_text();shape=collections.Counter(tuple(map(int,x)) for x in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',log));assert sum(k[1]*v for k,v in shape.items())==40960 and all(k[2]==0 for k in shape);desc.append({'prefill_batches':{'/'.join(map(str,k)):v for k,v in shape.items()},'decode':json.loads((p/'summary.json').read_bytes())['observed']})
    assert plans[0]==plans[1];ab=list(report[k] for k in ('base','candidate'));out={k:(ab[1]['rest_by_start'][k]/ab[0]['rest_by_start'][k]) for k in ('median_ttft_s','median_first_to_last_s')};return dict(rates=report['relative'],post_first_eight_ratio=out,observed=desc,mapped=ab[0],registered_bulk=ab[1],scope='Whole uninstrumented service pair with shared host CPU. Wall rates and client intervals are measurements; they do not isolate copy durations. Stage timings require an independent timeline.')

if __name__=='__main__':print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
