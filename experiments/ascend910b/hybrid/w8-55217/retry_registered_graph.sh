#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
tag=graph-reclaim
if [[ ${1:-} == retry-preflight ]];then
    old=$(cat "$q/graph-reclaim.started");test "$(cat "$old/exit")" != 0
    test ! -e p-device-graph-w8-statefix.OTnMRH/container.txt
    test -s p-device-graph-w8-statefix.OTnMRH/npu-before.txt
    test ! -s "$old/graph.log";tag=graph-reclaim-admission
fi
if [[ ${1:-} == retry-capture ]];then
    if ! bash run_gather_wave_ab.sh;then echo 'Prefill gather comparison incomplete; see per-stage evidence.' >&2;fi
    if ! bash qualify_k_weight_first.sh;then echo 'Weight-first CPU candidate did not qualify; retain component evidence.' >&2;fi
    if ! bash run_k_swiglu_lut.sh;then echo 'CPU SwiGLU calibration unfinished; see retained evidence.' >&2;fi
    prev=$(cat "$q/graph-reclaim-admission.started");test "$(cat "$prev/exit")" = 7
    grep -q 'Capture target decode NPU graph begin' p-device-graph-w8-statefix.rlEYKm/server.log
    export STRATA_P_COMPILE_CACHE="$PWD/graph-compile-cache.BeQQjs";tag=graph-reclaim-capture
fi
exec 8>"$q/$tag.lock";flock -n 8 || exit 1
[[ ! -e $q/$tag.started ]] || exit 0
series=$(cat "$q/host-budget.run");grep -qx 'graph failed' "$series/order";test -s "$series/eager.json"
grep -q 'MemoryError: layer 25: headroom' p-device-graph-w8-statefix.SIpD2e/server.log
out=$(mktemp -d graph-reclaim.XXXXXX);echo "$out" > "$q/$tag.started";trap 'echo "$?" > "$out/exit"' EXIT
plan=host-budget.2nejYv/plan.json;d=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f
STRATA_P_EXEC=device W8_MODE=graph STRATA_P_STARTUP_RECLAIM=1 P_CHECK_BATCH=1 STRATA_W8_PUBLISH_PREFILL=1 STRATA_P_SLOT_COUNT=160 STRATA_W8_SLOT_PLAN="$plan" STRATA_W8_SLOT_PLAN_SHA256="$d" bash run_p_device.sh w8 statefix p-graph-build.uS8l4a > "$out/graph.log" 2>&1
run=$(basename "$(tail -1 "$out/graph.log")");python3 verify_native_budget.py "$run" "$plan" graph > "$out/graph.json";echo "$run" > "$out/run"
