#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
if ! bash qualify_k_router_service.sh;then echo 'CPU routed input candidate did not pass; see isolated qualification.' >&2;fi
if ! bash run_k_routed_stages.sh;then echo 'CPU routed arithmetic comparison incomplete; see per-stage results.' >&2;fi
exec 7>"$q/bulk-service.lock"; flock -n 7 || exit 1
[[ ! -e $q/bulk-service.started ]] || exit 0
ab=$(cat "$q/registered-wave.started");test "$(cat "$ab/exit")" = 0
python3 - "$ab/prefill.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r['exact_all'] and r['physical_all_fields'] and r['samples']==100 and r['speedup']>1
PY
out=$(mktemp -d bulk-service.XXXXXX);echo "$out" > "$q/bulk-service.started";trap 'echo "$?" > "$out/exit"' EXIT
slots=host-budget.2nejYv/plan.json;d=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f
STRATA_P_EXEC=device W8_MODE=eager STRATA_P_STARTUP_RECLAIM=1 STRATA_W8_REGISTERED_WAVE=1 P_CHECK_BATCH=1 STRATA_W8_PUBLISH_PREFILL=1 STRATA_P_SLOT_COUNT=160 STRATA_W8_SLOT_PLAN="$slots" STRATA_W8_SLOT_PLAN_SHA256="$d" bash run_p_device.sh w8 statefix p-graph-build.ZSyG9l > "$out/eager.log" 2>&1
run=$(basename "$(tail -1 "$out/eager.log")");[[ $run =~ ^p-device-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];python3 verify_native_budget.py "$run" "$slots" eager > "$out/eager.json";python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$run" > "$out/prefix.json"
python3 - "$out/prefix.json" "$run/container.json" <<'PY'
import sys,json
r=json.load(open(sys.argv[1]));cfg=json.load(open(sys.argv[2]))[0];assert cfg['Image']=='sha256:c0e3fb4bc383af48ac4b264016e0f97423b33d71b9accd9d8586f5b4bf4fb8a5' and 'STRATA_W8_REGISTERED_WAVE=1' in cfg['Config']['Env'];assert r['all_comparable_logits_in_tolerance'] and r['prefix_match']==32
PY
echo "$run" > "$out/run"
