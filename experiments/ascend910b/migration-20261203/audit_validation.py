"""Recompute migration diagnostics directly from request records."""
import collections,json,re
from pathlib import Path
R=Path('/home/labuser/workspace/strata-910b-migration-20261203/runs/validation-20261204')
def read(p):return json.loads(p.read_text())
def texts(p):
 rows=[json.loads(l) for l in p.read_text().splitlines()]
 return {r['sequence']:''.join(c.get('text','') for ev in r['events'] for c in ev['data'].get('choices',[])) for r in rows}
result={'formal_acceptance':False,'scope':'migration short diagnostics; no repeated paired performance claim','stages':{}}
for stage in ('stock-eager','candidate-eager','stock-graph-mtp2'):
 d=R/stage
 if not d.exists():continue
 item={'status':read(d/'status.json') if (d/'status.json').exists() else None,'cells':{}}
 for c in (1,4,8,16):
  p=d/f'c{c}/summary.json'
  if not p.exists():continue
  s=read(p);cell={'success':s['passed'],'requests':s['attempted'],'output_tokens_s':s['output_tokens_s'],'metrics':s['metrics']}
  base=R/f'stock-eager/c{c}/requests.jsonl'
  if stage!='stock-eager' and base.exists():
   a,b=texts(base),texts(d/f'c{c}/requests.jsonl');cell['text_equal_requests']=sum(a[k]==b[k] for k in a);cell['text_total_requests']=len(a);cell['mismatch_sequences']=[k for k in a if a[k]!=b[k]]
  if (d/f'c{c}-dispatch.json').exists():
   rows=read(d/f'c{c}-dispatch.json')['rows'];cell['graph_replays']={stage:sum(r['count'] for r in rows if r['stage']==stage and r['event']=='replay') for stage in ('target','draft_decode','draft_prefill')}
  item['cells'][c]=cell
 if (d/'hbm-ready.txt').exists():
  m=re.search(r'(\d+)\s*/\s*65536',(d/'hbm-ready.txt').read_text());item['hbm_ready_mib']=int(m[1]) if m else None
 result['stages'][stage]=item
if 'stock-eager' in result['stages'] and 'candidate-eager' in result['stages']:
 a=read(R/'stock-eager/allocation.json');b=read(R/'candidate-eager/allocation.json')
 result['allocation_keys']={'stock':list(a),'candidate':list(b)}
(R/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
