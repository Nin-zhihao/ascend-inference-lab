"""One fixed prefill plus short decode in a separate, profiled server. Never report as throughput."""
import argparse,gzip,hashlib,json,re,subprocess,time,urllib.request
from collections import defaultdict
from pathlib import Path

def post(route,body):
    req=urllib.request.Request('http://127.0.0.1:18082/'+route,json.dumps(body).encode(),{'Content-Type':'application/json'});
    with urllib.request.urlopen(req,timeout=900) as r:assert r.status==200;return r.read()

def union(spans):
    end=None;total=0.
    for a,b in sorted(spans):
        if end is None or end<a:total+=b-a;end=b
        elif b>end:total+=b-end;end=b
    return total

def analyze(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:data=json.load(f)
    ev=data['traceEvents'] if isinstance(data,dict) else data; kinds=defaultdict(list);names={};rows=defaultdict(int)
    for e in ev:
        if e.get('ph')=='M' and e.get('name')=='process_name':names[str(e['pid'])]=str(e['args'].get('name',''))
    for e in ev:
        if e.get('ph')!='X' or not e.get('dur'):continue
        proc=names.get(str(e.get('pid')),'');label=e.get('name','');device=bool(re.search(r'Ascend Hardware|Device Tasks|Stream Tasks',proc,re.I));group=None
        if 'memcpy' in label.lower() and device:group='device_copy'
        elif device:group='other_device'
        elif re.search(r'aclrtMemcpy|acl\.rt\.memcpy|RuntimeMemcpy',label,re.I):group='host_copy_api'
        elif 'synchronize' in label.lower():group='host_sync_api'
        if group:kinds[group].append((float(e['ts']),float(e['ts'])+float(e['dur'])));rows[group]+=1
    return dict(trace=str(path),sha=hashlib.sha256(path.read_bytes()).hexdigest(),process_names=names,by_group={k:dict(count=rows[k],duration_sum_us=sum(b-a for a,b in v),interval_union_us=union(v)) for k,v in kinds.items()},device_copy_observed=bool(rows['device_copy']),note='Device category requires an identified hardware lane; missing lanes mean not observable. Overlapping group durations must not be added as wall time.')

def main(root,role):
    out=root/'profile';out.mkdir(exist_ok=False);source=Path('/home/labuser/workspace/strata-910b-migration-20261203/frozen-mixed-domain-1024.json');raw=source.read_bytes();ids=json.loads(raw)[0];assert len(ids)==1024
    req=dict(input_ids=ids,sampling_params=dict(temperature=0,max_new_tokens=8,ignore_eos=True));start=time.time();post('start_profile',dict(output_dir='/evidence/profile',activities=['CPU','GPU'],with_stack=False,record_shapes=False,merge_profiles=False));
    try: resp=json.loads(post('generate',req));assert len(resp['output_ids'])==resp['meta_info']['completion_tokens']==8 and resp['meta_info']['prompt_tokens']==1024
    finally: post('stop_profile',{})
    (root/'profile-response.json').write_text(json.dumps(resp))
    base=json.loads(Path('b0-eager-w8-statefix.vxbUdO/response.json').read_bytes())['output_ids']
    assert resp['output_ids']==base[:8]
    captured = export_traces(out)
    summary=dict(role=role,input_sha=hashlib.sha256(raw).hexdigest(),start=start,end=time.time(),committed_ids=resp['output_ids'],traces=[analyze(p) for p in captured])
    (root/'trace-summary.json').write_text(json.dumps(summary,indent=2))


def export_traces(profile):
    # The profiler creates root-owned subdirectories. Copy only ordinary trace files
    # from this experiment, keeping the original permissions and the service untouched.
    source = profile.resolve(strict=True)
    found = subprocess.check_output(['sudo','-n','find','-P',str(source),'-type','f','(',
        '-name','trace_view.json','-o','-name','trace_view.json.gz','-o','-name','*.trace.json.gz',')','-print0'])
    import os
    traces = []
    for index, raw in enumerate(sorted(filter(None, found.split(b'\0')))):
        path = Path(os.fsdecode(raw)); path.relative_to(source)
        target = source.parent / f'exported-trace-{index}.json.gz'
        cmd = ['cat'] if path.suffix == '.gz' else ['gzip','-c']
        with target.open('xb') as dest:
            subprocess.run(['sudo','-n',*cmd,'--',str(path)],stdout=dest,check=True)
        traces.append(target)
    if not traces:
        raise FileNotFoundError(f'No completed profiler traces under {source}')
    return traces


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('role');a=p.parse_args();main(a.run,a.role)
