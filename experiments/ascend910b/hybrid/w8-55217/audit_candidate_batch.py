"""Verify the service really used the candidate and the requested decode sizes."""
import argparse,json,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('build',type=Path);p.add_argument('base',type=Path);a=p.parse_args();d=a.run
get=lambda f:json.loads(f.read_text());container=get(d/'container.json')[0]; assert container['Image']==(a.build/'image.id').read_text().strip();assert container['Config']['Labels']['org.strata.source']==(a.build/'source').read_text().strip()
assert container['HostConfig']['Memory']==container['HostConfig']['MemorySwap']==48*2**30
assert get(d/'final-state.json')['OOMKilled']==False and get(d/'final-state.json')['ExitCode']==0
log=(d/'server.log').read_text(errors='replace'); assert 'STRATA_FORWARD' in log and 'backend=acl_sync_mmap' in log
assert "'speculative_algorithm': None" in log and "'disable_cuda_graph': True" in log
obs=[json.loads(i) for i in (d/'batch-observed.jsonl').read_text().splitlines()];ref=get(a.base/'batch-references.json')['responses']; results=[]
for c in [1,4,8,16]:
    batch=get(d/f'batch-{c}.json');actual=[i['rows'] for i in obs if i['requested']==str(c) and i['mode']=='DECODE'];assert len(batch)==c and c in actual,(c,actual);assert all(t['output_ids']==ref[i]['output_ids'] and t['meta_info']['finish_reason']['type']=='stop' for i,t in enumerate(batch));results.append(dict(requests=c,decode_rows=actual,exact=len(batch),e2e_s=[t['meta_info']['e2e_latency'] for t in batch]))
print(json.dumps(results,indent=2))
