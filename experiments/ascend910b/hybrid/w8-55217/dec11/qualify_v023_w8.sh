#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d g6-v023-series.XXXXXX); echo "$out";trap 'echo $? > "$out/exit"' EXIT
for mode in eager graph-only graph-mtp;do
 set +e;bash run_v023_w8.sh "$mode" > "$out/$mode.log" 2>&1; rc=$?; set -e
 r=$(head -1 "$out/$mode.log"); [[ $r =~ ^g6-v023-(eager|graph-only|graph-mtp)\.[A-Za-z0-9]{6}$ ]];echo "$mode $r $rc" >> "$out/order"
 # Hardware/model startup failure before the first health check invalidates this
 # mode. Only try graph-specific alternatives after a runnable eager baseline.
 if [[ $mode == eager && ! -s $r/ready ]];then exit 1;fi
done
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); rows={}
for line in (out/'order').read_text().splitlines():
 mode,r,exit_code=line.split();p=Path(r);cells={};cfg=json.loads((p/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:83620f2513efb9de81ad65734d7e68449222e39da1e7604ee13197cf2a4ddcdc' and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30
 for c in (4,8,16):
    path=p/f'c{c}/summary.json';cells[c]=json.loads(path.read_bytes()) if path.exists() else None
 rows[mode]=dict(run=r,exit=int(exit_code),cells=cells,oom=cfg['State']['OOMKilled'])
(out/'summary.json').write_text(json.dumps(dict(runs=rows,scope='v0.23.0.post1 supplemental W8 reference on the same 910B. v0.30 has distinct CANN and remains a separate target. Graph coverage must be observed in target dispatch. Each cell 1024/128, quick service comparison only.'),indent=2))
PY
