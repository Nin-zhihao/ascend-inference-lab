#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
if ! bash qualify_h_calibrated.sh;then echo 'Calibrated H1 full-model check incomplete; retain independent paging tests.' >&2;fi
q=service-qualification.WXjO1w;exec 6>"$q/gather-service.lock";flock -n 6 || exit 1
[[ ! -e $q/gather-service.started ]] || exit 0
ab=$(cat "$q/gather-wave.started");test "$(cat "$ab/exit")" = 0
python3 - "$ab/prefill.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));assert r['exact_all'] and r['physical_all_fields'] and r['arms']==['bulk','gather'] and r['samples']==100 and r['speedup']>1
PY
out=$(mktemp -d gather-service.XXXXXX);echo "$out" > "$q/gather-service.started";trap 'echo "$?" > "$out/exit"' EXIT
slots=host-budget.2nejYv/plan.json;d=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f
STRATA_P_EXEC=device W8_MODE=eager STRATA_P_STARTUP_RECLAIM=1 STRATA_W8_GATHER_WAVE=1 P_CHECK_BATCH=1 STRATA_W8_PUBLISH_PREFILL=1 STRATA_P_SLOT_COUNT=160 STRATA_W8_SLOT_PLAN="$slots" STRATA_W8_SLOT_PLAN_SHA256="$d" bash run_p_device.sh w8 statefix p-graph-build.GW3xe9 > "$out/eager.log" 2>&1
run=$(basename "$(tail -1 "$out/eager.log")");python3 verify_native_budget.py "$run" "$slots" eager > "$out/eager.json";python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$run" > "$out/prefix.json"
python3 - "$out/prefix.json" "$run/container.json" <<'PY'
import sys,json
r=json.load(open(sys.argv[1]));cfg=json.load(open(sys.argv[2]))[0];assert cfg['Image']=='sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc' and 'STRATA_W8_GATHER_WAVE=1' in cfg['Config']['Env'];assert r['all_comparable_logits_in_tolerance'] and r['prefix_match']==32
PY
W8_SERVICE_SCOPE=same-c8 bash run_eager_screen.sh gather-eager g1-candidate.3hVkQW > "$out/benchmark.log" 2>&1
bench=$(basename "$(tail -1 "$out/benchmark.log")");[[ $bench =~ ^same-c8-gather-eager\.[a-zA-Z0-9]{6}$ ]];series=$(cat "$q/quick-c8-repair.started");grep -E '^(base|mapped-eager|bulk-eager) ' "$series/order" > "$out/order";echo "gather-eager $bench" >> "$out/order";python3 compare_same_c8.py "$out" > "$out/summary.json"
