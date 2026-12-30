"""Deterministic log fixtures, never used as hardware evidence."""
import json

from .audit import CPU
from .prepare import VERSIONS


def simulate(folder, name, groups, gms, memory):
    base = folder / 'logs' / name
    base.parent.mkdir(exist_ok=True)
    affinity = {'1:fixture':CPU}
    events = [dict(cpuset=CPU,host_allowed=CPU,weights=VERSIONS['weights_revision']),
              dict(service='fixture',ascend='fixture',affinity=affinity)]
    log = ['ACL graph replay is active', 'num_spec_tokens=2']
    ok = 'POST /v1/completions HTTP/1.1" 200 OK'
    if gms:
        log.extend(['GMS_ALIGN_APPLIED','reset_prefix_cache?reset_external=false'])
        for group in groups:
            for x in group:
                events.append(dict(prime=dict(sample_id=x['sample_id'],cache_namespace=x['salt'])))
                log.append(ok)
    for path in (['memory','ssd'] if memory else ['ssd'] if gms else ['gm']):
        for group in groups:
            rows = []
            for i,x in enumerate(group):
                req = f'fixture-{name}-{len(events)}-{i}:'
                n = len(x['prompt_token_ids'])
                rows.append(dict(sample_id=x['sample_id'],request_id=req,cache_namespace=x['salt'],prompt_tokens=n,
                                 output_text='fixture',output_token_ids=[0],finish_reason='stop',elapsed_seconds=0,
                                 top_k=[{f'token_id:{j}':-j for j in range(10)}]))
                log.append(ok)
                if gms:
                    log.append(f'{req} need to load: 1024')
            ext = 1024*len(rows) if gms else 0
            counts = dict(local_cache_hit=0,external_kv_transfer=ext,local_compute=sum(r['prompt_tokens'] for r in rows)-ext)
            before = dict(affinity=affinity,metrics={},ops=0,io={'engine':0})
            reads = int(path=='ssd')
            after = dict(affinity=affinity,metrics=counts,ops=reads,io={'engine':reads*4096})
            events.append(dict(path=path,rows=rows,before=before,after=after,peak=min(8,len(group))))
    base.with_suffix('.log').write_text('\n'.join(log))
    base.with_suffix('.jsonl').write_text('\n'.join(map(json.dumps,events)))
