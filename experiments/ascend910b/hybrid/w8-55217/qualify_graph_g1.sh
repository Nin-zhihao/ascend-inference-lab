#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 6>"$q/graph-g1.lock";flock -n 6 || exit 1
if [[ -e $q/graph-g1.started ]];then
    previous=$(cat "$q/graph-g1.started")
    [[ -s $previous/exit && $(cat "$previous/exit") != 0 ]] || exit 0
fi
g=$(cat "$q/graph-reclaim-capture.started");test "$(cat "$g/exit")" = 0
out=$(mktemp -d graph-g1.XXXXXX);echo "$out" > "$q/graph-g1.started";trap 'echo "$?" > "$out/exit"' EXIT
ref='';for role in base candidate;do
    W8_G1_IMPL=graph-mapped G1_LIMIT=300 bash run_g1_service.sh "$role" "$ref" > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");[[ $run =~ ^g1-$role\.[A-Za-z0-9]{6}$ ]];echo "$role $run" >> "$out/order"
    python3 - "$run" "$role" <<'PY'
import json,sys
from pathlib import Path
r,role=Path(sys.argv[1]),sys.argv[2];cfg=json.loads((r/'container.json').read_bytes())[0];want=Path('p-graph-build.uS8l4a/image.id').read_text().strip() if role=='candidate' else 'sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802';assert cfg['Image']==want and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and not cfg['State']['OOMKilled'];assert 'No running processes found in NPU 0' in (r/'npu-after.txt').read_text();assert len(list((r/'g1').glob('*/dispatch.jsonl')))==300
for f in (r/'g1').glob('*/dispatch.jsonl'):
    rows=list(map(json.loads,f.read_text().splitlines()));assert len(rows)==32 and [s['step'] for s in rows]==list(range(32)) and not rows[0]['replayed'] and all(s['replayed'] and s['mode']=='DECODE' for s in rows[1:])
PY
    if [[ $role == base ]];then ref=$run;else cmp "$ref/g1-source.sha256" "$run/g1-source.sha256";cmp "$ref/tp_worker.py" "$run/tp_worker.py";python3 verify_g1.py g1-frozen.json "$ref" "$run" > "$out/paired-verification.json";fi
done
