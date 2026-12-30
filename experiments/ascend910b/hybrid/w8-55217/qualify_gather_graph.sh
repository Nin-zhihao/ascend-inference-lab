#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
if ! bash qualify_k_native_swiglu.sh retry-health;then echo 'CPU calibrated retry did not qualify; see separate health and precision evidence.' >&2;fi
if ! bash qualify_h_calibrated.sh;then echo 'Calibrated H1 did not qualify; keeping graph measurements independent.' >&2;fi
q=service-qualification.WXjO1w;exec 6>"$q/gather-graph.lock";flock -n 6 || exit 1
[[ ! -e $q/gather-graph.started ]] || exit 0
g=$(cat "$q/gather-service.started");test "$(cat "$g/exit")" = 0;series=$(cat "$q/quick-c8-repair.started");grep -q '^graph-base ' "$series/order";grep -q '^graph-mapped ' "$series/order"
out=$(mktemp -d gather-graph.XXXXXX);echo "$out" > "$q/gather-graph.started";trap 'echo "$?" > "$out/exit"' EXIT
slots=host-budget.2nejYv/plan.json;d=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f
STRATA_P_EXEC=device W8_MODE=graph STRATA_P_STARTUP_RECLAIM=1 STRATA_W8_GATHER_WAVE=1 P_CHECK_BATCH=1 STRATA_W8_PUBLISH_PREFILL=1 STRATA_P_SLOT_COUNT=160 STRATA_W8_SLOT_PLAN="$slots" STRATA_W8_SLOT_PLAN_SHA256="$d" bash run_p_device.sh w8 statefix p-graph-build.GW3xe9 > "$out/service.log" 2>&1
run=$(basename "$(tail -1 "$out/service.log")");python3 verify_native_budget.py "$run" "$slots" graph > "$out/graph.json";python3 - "$run" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);v=json.loads((r/'graph-coverage/coverage.json').read_bytes());cfg=json.loads((r/'container.json').read_bytes())[0];assert v['image']==cfg['Image']=='sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc' and 'STRATA_W8_GATHER_WAVE=1' in cfg['Config']['Env'];assert v['exact']==136 and [c['requested'] for c in v['cases']]==list(range(1,17)) and all(c['eager_fallbacks']==0 for c in v['cases'])
PY
cid=$(cat "$run/container.txt");test "$(sudo -n docker inspect -f '{{.State.Running}}' "$cid")" = false;mkdir "$out/triton";sudo -n docker cp "$cid:/root/.cache/sglang/triton/." "$out/triton";echo "$run" > "$out/smoke.ok"
W8_SERVICE_SCOPE=same-c8 bash run_eager_screen.sh graph-gather g1-candidate.3hVkQW > "$out/perf.log" 2>&1
perf=$(basename "$(tail -1 "$out/perf.log")");[[ $perf =~ ^same-c8-graph-gather\.[A-Za-z0-9]{6}$ ]];grep -E '^(graph-base|graph-mapped) ' "$series/order" > "$out/order";echo "graph-gather $perf" >> "$out/order";python3 compare_same_c8.py "$out" > "$out/summary.json"
