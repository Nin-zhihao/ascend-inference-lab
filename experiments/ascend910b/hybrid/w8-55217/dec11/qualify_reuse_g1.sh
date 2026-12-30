#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=$(mktemp -d reuse-g1-follow.XXXXXX);echo "$q";trap 'echo $? > "$q/exit"' EXIT
# Wait for the exact producer, including time it spends in the shared board queue.
python3 - <<'PY'
import os,select
from pathlib import Path
p=Path('reuse-prefill-driver.aR2UDl');pid=int((p/'pid').read_text())
try:fd=os.pidfd_open(pid)
except ProcessLookupError:pass
else:
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    if cmd[:2]==[b'bash',b'run_reuse_prefill_layer.sh']:
        selector=select.poll();selector.register(fd,select.POLLIN);selector.poll()
    os.close(fd)
PY
r=$(head -1 reuse-prefill-driver.aR2UDl/log);[[ $r =~ ^reuse-prefill-layers\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$q/layer-run";test "$(cat "$r/exit")" = 0
python3 - "$r" "$q" <<'PY'
import json,statistics,sys
from pathlib import Path
r,q=map(Path,sys.argv[1:]);data=[json.loads(s) for s in (r/'result.jsonl').read_bytes().splitlines()];assert [s['between_decode'] for s in data]==[False,True];assert json.loads((r/'recovery.json').read_bytes())['prefill_recovered'];items=[]
for row in data:
 x,y=[row['raw_us'][k] for k in ('false','true')];assert len(x)==len(y)==100 and all(v>0 for v in x+y);items.append(statistics.median(x)/statistics.median(y))
(q/'layer-review.json').write_text(json.dumps(dict(speed_ratios=items,payload=[s['payload'] for s in data]),indent=2))
if max(items)<=1: print('No measured layer benefit in either tested sequence; do not promote.');sys.exit(3)
PY
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
ref=g1-base.UpbHmk; test -s "$ref/g1-result.json"
W8_G1_IMPL=graph-gather G1_LIMIT=300 bash run_reuse_g1_service.sh candidate "$ref" > "$q/g1.log" 2>&1
r=$(basename "$(tail -1 "$q/g1.log")");[[ $r =~ ^g1-candidate\.[A-Za-z0-9]{6}$ ]];echo "$r" > "$q/g1-run"
python3 - "$r" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);c=json.loads((r/'container.json').read_bytes())[0];assert c['Image']==Path('p-reuse-prefill.kinN9F/image.id').read_text().strip() and c['HostConfig']['Memory']==c['HostConfig']['MemorySwap']==48*2**30 and not c['State']['OOMKilled'];assert {'STRATA_W8_GATHER_WAVE=1','STRATA_W8_REUSE_PREFILL=1','STRATA_W8_PUBLISH_PREFILL=1','STRATA_W8_DEVICE_PAGER=1'} <= set(c['Config']['Env']);runs=list((r/'g1').glob('*/dispatch.jsonl'));assert len(runs)==300
for f in runs:
 rows=[json.loads(s) for s in f.read_bytes().splitlines()];assert len(rows)==32 and not rows[0]['replayed'] and all(x['replayed'] and x['mode']=='DECODE' for x in rows[1:])
PY
cmp "$ref/g1-source.sha256" "$r/g1-source.sha256";cmp "$ref/tp_worker.py" "$r/tp_worker.py";python3 verify_g1.py g1-frozen.json "$ref" "$r" > "$q/verification.json"
python3 -c 'import json,sys;assert json.load(open(sys.argv[1]))["passed"]' "$q/verification.json"
