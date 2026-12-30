#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d gather-mode-pair.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
touch "$out/order"
for role in gather-eager graph-gather graph-gather gather-eager;do
   i=$(wc -l < "$out/order" 2>/dev/null || echo 0)
   W8_SERVICE_SCOPE=same-c8 bash run_gather_pair_service.sh "$role" g1-candidate.3hVkQW > "$out/run-$i.log" 2>&1
   r=$(basename "$(tail -1 "$out/run-$i.log")");[[ $r == same-c8-$role.* ]];echo "$role $r" >> "$out/order"
done
python3 - "$out" <<'PY'
from pathlib import Path
import json,sys,statistics
p=Path(sys.argv[1]);read=lambda f:json.loads(f.read_bytes());rows=[];seals=set();ids=set();previous='';roles=['gather-eager','graph-gather','graph-gather','gather-eager']
for n,line in enumerate((p/'order').read_text().splitlines()):
 role,name=line.split();assert role==roles[n];r=Path(name);cfg=read(r/'container.json')[0];assert cfg['Image']=='sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc' and cfg['Id'] not in ids and cfg['Created']>previous and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30;ids.add(cfg['Id']);previous=cfg['Created'];env=set(cfg['Config']['Env']);assert {'STRATA_W8_GATHER_WAVE=1','STRATA_W8_DEVICE_PAGER=1','STRATA_W8_SLOT_PLAN_SHA256=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'}<=env;cell=r/'cells/1024-128-c8';m=read(cell/'manifest.json');v=read(cell/'summary.json');assert v['ok']==v['attempted']==40 and v['full_concurrency_seen'] and v['observed']['graph_steps']==(v['observed']['steps'] if role=='graph-gather' else 0);seals.add((m['population_sha'],m['client_sha']));rows.append(dict(role=role,run=name,metrics=v))
assert len(seals)==1 and len(rows)==4;ratios=[rows[g]['metrics']['committed_tok_s']/rows[e]['metrics']['committed_tok_s'] for e,g in [(0,1),(3,2)]];(p/'result.json').write_text(json.dumps(dict(rows=rows,paired_ratios=ratios,median=statistics.median(ratios),scope='C8, 1K/128, 40 requests per arm, AB/BA, same six-field pager and prefill implementation; R&D screen'),indent=2))
PY
