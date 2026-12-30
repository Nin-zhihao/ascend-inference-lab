#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;tag=k-native-swiglu
if [[ ${1:-} == retry-health ]];then
    old=$(cat "$q/$tag.started");test "$old" = k-native-swiglu.N9slrY;run=$(cat "$old/run");test "$(cat "$old/smoke.exit")" = 22;test ! -e "$run/npu-ready.txt";test ! -e "$run/response.json";test ! -s "$old/prefix.json";grep -q '503' "$old/launch.log";grep -q 'Load weight end' "$run/server.log";grep -q 'No running processes found in NPU 0' "$run/npu-after.txt";tag=k-native-swiglu-health;export W8_K_HEALTH_RETRY=1
fi
exec 6>"$q/$tag.lock";flock -n 6 || exit 1
[[ ! -e $q/$tag.started ]] || exit 0
b=k-w8-build.IfxwJL;test "$(cat "$b/source")" = 3b528daedaa51ce89df3154dcc0159584c942d2b
python3 - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('k-swiglu-lut.gUgXND/real.json').read_bytes());assert len(r)==5 and sum(z['rows'] for z in r)==14523 and all(z['known_values']==z['values'] and z['lut_down_diff']==z['lut_scale_diff']==z['lut_int8_diff']==0 for z in r)
PY
out=$(mktemp -d k-native-swiglu.XXXXXX);echo "$out" > "$q/$tag.started";trap 'echo "$?" > "$out/exit"' EXIT
if env P_CHECK_BATCH=1 STRATA_K_ROUTER_INPUT=1 STRATA_K_WEIGHT_FIRST=1 STRATA_K_NATIVE_SWIGLU=1 bash run_k_service.sh w8 statefix "$b" > "$out/launch.log" 2>&1;then echo 0 > "$out/smoke.exit";else echo "$?" > "$out/smoke.exit";fi
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^k-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$r" > "$out/prefix.json"
python3 - "$r" "$out" <<'PY'
import json,sys
from pathlib import Path
r,o=map(Path,sys.argv[1:]);cfg=json.loads((r/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:4e9dce26595b90e8b4538863619401599fab5aa71e720a9104ac7353fd56b632' and {'STRATA_K_NATIVE_SWIGLU=1','STRATA_K_WEIGHT_FIRST=1','STRATA_K_ROUTER_INPUT=1'}<=set(cfg['Config']['Env']);a=json.loads((o/'prefix.json').read_bytes());assert len(a['comparable_steps'])==33 and a['all_comparable_logits_in_tolerance'] and (o/'smoke.exit').read_text().strip()=='0'
PY
