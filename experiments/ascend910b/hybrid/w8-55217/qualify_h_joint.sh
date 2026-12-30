#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
if ! bash qualify_k_native_swiglu.sh;then echo 'Calibrated CPU SwiGLU candidate did not qualify; see full-model results.' >&2;fi
if ! bash qualify_gather_service.sh;then echo 'Prefill gather service not qualified; retain layer evidence.' >&2;fi
if ! bash qualify_gather_graph.sh;then echo 'Combined eager prefill gather and decode graph not qualified; see run evidence.' >&2;fi
if ! bash run_registered_service_profile.sh;then echo 'Registered service profile incomplete; keep timing results independent.' >&2;fi
if ! bash run_concurrency_ladder.sh;then echo 'Matched C4/C8/C16 ladder incomplete; see per-arm raw data.' >&2;fi
if ! bash qualify_graph_g1.sh;then echo 'Graph-only G1 incomplete; see per-case evidence.' >&2;fi
if ! bash qualify_k_cal_g1.sh;then echo 'Calibrated CPU full G1 incomplete; see per-case evidence.' >&2;fi
exec 7>"$q/h-joint.lock";flock -n 7 || exit 1
[[ ! -e $q/h-joint.started ]] || exit 0
python3 - "$q/h-prefix.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r['comparable_steps'][0]['max_abs']==0 and r['comparable_steps'][1]['over_tolerance']>0
PY
out=$(mktemp -d h-joint-check.XXXXXX);echo "$out" > "$q/h-joint.started";trap 'echo "$?" > "$out/exit"' EXIT
export STRATA_H_PLACEMENT="$PWD/causal-cold-routes.json" STRATA_H_PLACEMENT_SHA256=fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a
if env STRATA_H_NATIVE_JOINT=1 STRATA_H_POLICY=H STRATA_H_RETURN=H1 P_CHECK_BATCH=1 bash run_h_service.sh w8 statefix h-w8-build.3vhvjM > "$out/launch.log" 2>&1;then echo 0 > "$out/smoke.exit";else echo "$?" > "$out/smoke.exit";fi
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^h-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];grep -q 'STRATA_H_FORWARD mode=H1 combine=native_joint' "$r/server.log"
python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$r" > "$out/prefix.json"
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);r=json.loads((p/'prefix.json').read_text());assert r['all_comparable_logits_in_tolerance'] and r['prefix_match']==32 and (p/'smoke.exit').read_text().strip()=='0'
PY
