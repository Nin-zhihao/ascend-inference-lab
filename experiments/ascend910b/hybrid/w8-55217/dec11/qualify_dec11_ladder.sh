#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock; flock -w 14400 9
out=$(mktemp -d dec11-ladder.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
python3 - <<'PY'
import json
from pathlib import Path
q=Path('qualification-dec11.feYQS2');assert (q/'exit').read_text().strip()=='0' and json.loads((q/'gather-verification.json').read_bytes())['passed'];assert Path((q/'gather.log').read_text().strip()).name=='g1-candidate.AON4iz'
PY
roles=(graph-base graph-gather); if [[ $(cat h-cal-formal.BW9Auo/exit) == 0 ]];then roles+=(h-cal);fi
for role in "${roles[@]}";do
    W8_SERVICE_SCOPE=concurrency-ladder bash run_dec11_ladder.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");echo "$role $run" >> "$out/order"
    python3 - "$role" "$run" <<'PY'
import json,sys
from pathlib import Path
role,name=sys.argv[1:];r=Path(name);assert name.startswith('concurrency-ladder-'+role+'.');cfg=json.loads((r/'container.json').read_bytes())[0];expected={'graph-base':'9bb457f08c8f','graph-gather':'8f04d5fc236d','h-cal':'76ead107a660'}[role];assert cfg['Image'].startswith('sha256:'+expected) and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30
for c in (4,8,16):
 v=json.loads((r/f'cells/1024-128-c{c}/summary.json').read_bytes());assert v['ok']==v['attempted']==max(30,5*c) and v['full_concurrency_seen'] and (v['observed']['graph_steps']>0)==role.startswith('graph-')
PY
done
