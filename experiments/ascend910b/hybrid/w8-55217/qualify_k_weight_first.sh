#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 6>"$q/k-weight-first.lock";flock -n 6 || exit 1
[[ ! -e $q/k-weight-first.started ]] || exit 0
b=k-w8-build.imdVLG;test "$(cat "$b/source")" = d51e2cfce0afd621395a34561ff5d1c64b1b7660
python3 - <<'PY'
import json
from pathlib import Path
r=list(map(json.loads,Path('k-routed-stages.Hdjb02/layers.jsonl').read_text().splitlines()));assert len(r)==5 and sum(z['cold_routes'] for z in r)==14523
assert all(z['stages'][k+'_weight_first']['different']==0 for z in r for k in ('gate','down'))
PY
out=$(mktemp -d k-weight-first.XXXXXX);echo "$out" > "$q/k-weight-first.started";trap 'echo "$?" > "$out/exit"' EXIT
if env P_CHECK_BATCH=1 STRATA_K_ROUTER_INPUT=1 STRATA_K_WEIGHT_FIRST=1 bash run_k_service.sh w8 statefix "$b" > "$out/launch.log" 2>&1;then echo 0 > "$out/smoke.exit";else echo "$?" > "$out/smoke.exit";fi
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^k-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$r" > "$out/prefix.json"
python3 - "$r" "$out" <<'PY'
import json,sys
from pathlib import Path
r,o=map(Path,sys.argv[1:]);cfg=json.loads((r/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:e285b06eb8a9df07655c668c1cd5e35de33811c78a22fd169281503bc7ee5261' and {'STRATA_K_WEIGHT_FIRST=1','STRATA_K_ROUTER_INPUT=1'}<=set(cfg['Config']['Env']);a=json.loads((o/'prefix.json').read_bytes());assert len(a['comparable_steps'])==33 and a['all_comparable_logits_in_tolerance'] and (o/'smoke.exit').read_text().strip()=='0'
PY
