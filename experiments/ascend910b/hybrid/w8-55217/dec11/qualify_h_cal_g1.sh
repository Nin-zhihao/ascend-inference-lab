#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock; flock -n 9
ref=g1-base.RV1mIk; test "$(cat h-calibrated.IRHK5g/exit)" = 0
out=$(mktemp -d h-cal-formal.XXXXXX); echo "$out"; trap 'echo $? > "$out/exit"' EXIT
W8_G1_IMPL=h-cal G1_LIMIT=300 bash run_h_cal_g1_service.sh candidate "$ref" > "$out/launch.log" 2>&1
run=$(basename "$(tail -1 "$out/launch.log")"); [[ $run =~ ^g1-candidate\.[[:alnum:]]{6}$ ]]; echo "$run" > "$out/run"; cmp "$ref/g1-source.sha256" "$run/g1-source.sha256"
python3 - "$run" "$ref" <<'PY'
import json,sys,re
from pathlib import Path
r,b=map(Path,sys.argv[1:]); a,base=[json.loads((i/'container.json').read_bytes())[0] for i in (r,b)];assert a['Image']=='sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a';assert a['Config']['Cmd']==base['Config']['Cmd'] and a['HostConfig']['Memory']==a['HostConfig']['MemorySwap']==48*2**30
assert [(m['Source'],m['RW']) for m in a['Mounts'] if m['Destination']=='/model']==[(m['Source'],False) for m in base['Mounts'] if m['Destination']=='/model']; text=(r/'server.log').read_text();assert len(set(re.findall(r'STRATA_H_INIT layer=(\d+) hot=128',text)))==40 and re.search(r'STRATA_H_FORWARD mode=H1 combine=native_joint .*cold_routes=[1-9]',text)
PY
python3 verify_g1.py g1-frozen.json "$ref" "$run" > "$out/paired-verification.json"
