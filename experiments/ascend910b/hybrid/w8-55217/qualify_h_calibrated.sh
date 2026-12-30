#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 6>"$q/h-calibrated.lock";flock -n 6 || exit 1
[[ ! -e $q/h-calibrated.started ]] || exit 0
tag=k-native-swiglu;if [[ -s $q/k-native-swiglu-health.started ]];then tag=k-native-swiglu-health;fi;k=$(cat "$q/$tag.started");test -s "$k/exit";if [[ $(cat "$k/exit") != 0 ]];then echo 'Calibrated K failed full-model precision; do not promote H.';exit 0;fi
b=h-w8-build.Z5mZgb;out=$(mktemp -d h-calibrated.XXXXXX);echo "$out" > "$q/h-calibrated.started";trap 'echo "$?" > "$out/exit"' EXIT
export STRATA_H_PLACEMENT="$PWD/causal-cold-routes.json" STRATA_H_PLACEMENT_SHA256=fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a
if env STRATA_H_NATIVE_JOINT=1 STRATA_H_CALIBRATED=1 STRATA_H_POLICY=H STRATA_H_RETURN=H1 P_CHECK_BATCH=1 bash run_h_service.sh w8 statefix "$b" > "$out/launch.log" 2>&1;then echo 0 > "$out/smoke.exit";else echo "$?" > "$out/smoke.exit";fi
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^h-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$r" > "$out/prefix.json"
python3 - "$r" "$out" <<'PY'
import json,sys,re
from pathlib import Path
r,o=map(Path,sys.argv[1:]);cfg=json.loads((r/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a' and {'STRATA_K_NATIVE_SWIGLU=1','STRATA_K_WEIGHT_FIRST=1','STRATA_K_ROUTER_INPUT=1','STRATA_H_NATIVE_JOINT=1'}<=set(cfg['Config']['Env']);assert re.search(r'STRATA_H_FORWARD mode=H1 combine=native_joint .*cold_routes=[1-9]',(r/'server.log').read_text());a=json.loads((o/'prefix.json').read_bytes());assert len(a['comparable_steps'])==33 and a['all_comparable_logits_in_tolerance'] and (o/'smoke.exit').read_text().strip()=='0'
PY
