#!/usr/bin/env bash
# Stock SGLang eager smoke on x86-lab with a frozen W4 or W8 checkpoint.
set -euo pipefail
variant=${1:-w4}
state_layout=${2:-stock}
case "$variant" in
    w4|w8) ;;
    *) printf 'Usage: %s [w4|w8] [stock|statefix]\n' "$0" >&2; exit 2 ;;
esac
case "$state_layout" in
    stock|statefix) ;;
    *) printf 'Usage: %s [w4|w8] [stock|statefix]\n' "$0" >&2; exit 2 ;;
esac
[[ $variant == w8 && $state_layout == statefix ]] || exit 2
build=${3:?provide the verified build directory}
image=$(cat "$build/image.id"); [[ $image =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1
[[ $(sudo -n docker image inspect --format '{{.Id}}' "$image") == "$image" ]]
[[ $(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$image") == "$(cat "$build/source")" ]]
[[ $(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.backend"}}' "$image") == acl_mapped_device ]]
if [[ $build == p-graph-build.8wVHIz ]];then bash recover_g2_observer.sh;fi
if [[ $build == p-graph-build.T9dSBp && ${STRATA_P_EXEC:-device} == ring ]];then
    if ! bash retry_registered_graph.sh;then echo 'Registered graph retry failed; see graph-reclaim evidence.' >&2;fi
fi
migration=/home/labuser/workspace/strata-910b-migration-20261203
mode=${W8_MODE:?use eager or graph}; case $mode in eager|graph) ;; *) exit 2 ;; esac
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/p-device-$mode-$variant-$state_layout.XXXXXX)
name="strata-hybrid-$(basename "$out")"
docker=(sudo -n docker)
"${docker[@]}" image inspect "$image" >"$out/image.json"
npu-smi info >"$out/npu-before.txt"
python3 "$(dirname "$0")/check_npu_idle.py" "$out/npu-before.txt"
if ss -Hlt 'sport = :18082' | grep -q .; then
    printf '%s\n' 'Port 18082 is occupied.' >&2
    exit 1
fi
# The prior candidate validated a ~38.5 GiB process cgroup high-water mark.
# Retain the 48 GiB no-swap quota and layerwise 3 GiB reserve. For this
# explicit retry allow available host memory to settle after process teardown.
if [[ ${STRATA_P_STARTUP_RECLAIM:-0} == 1 ]];then
    for ((attempt=0;attempt<30;attempt++));do
        grep '^MemAvailable:' /proc/meminfo >> "$out/prelaunch-memory.txt"
        awk '/^MemAvailable:/ {ok=$2 >= 48*1024*1024} END {exit !ok}' /proc/meminfo && break
        sleep 2
    done
fi
awk '/^MemAvailable:/ { if ($2 >= 48*1024*1024) passed=1 } END { exit !passed }' /proc/meminfo
cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim
     --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16
     --chunked-prefill-size 4096 --disable-radix-cache --disable-cuda-graph
     --dtype bfloat16 --device npu --random-seed 42
     --forward-hooks '[{"name":"frozen_logits","target_modules":["*logits_processor"],"hook_factory":"b0_observer:logits","config":{"root":"/evidence"}},{"name":"weight_inventory","target_modules":["*.mlp.experts"],"hook_factory":"b0_observer:experts","config":{"root":"/evidence"}}]')
cmd+=(--max-total-tokens 517504 --decode-log-interval 1)
if [[ ${B0_TRACE_ROUTES:-0} == 1 ]]; then
    [[ "$mode" == eager ]] || { echo 'Route probe requires eager'; exit 2; }
    idx=$((${#cmd[@]} - 3))
    cmd[$idx]="${cmd[$idx]%]}"',{"name":"routes","target_modules":["*.mlp.experts"],"hook_factory":"b0_observer:routes","config":{"root":"/evidence"}}]'
fi
if [[ "$mode" == graph ]]; then
    graph_cmd=();skip=0
    for arg in "${cmd[@]}"; do
        if ((skip)); then skip=0; continue; fi
        case "$arg" in --forward-hooks) skip=1 ;; --disable-cuda-graph) ;; *) graph_cmd+=("$arg") ;; esac
    done
    cmd=("${graph_cmd[@]}" --cuda-graph-bs-decode {1..16} --disable-cuda-graph-padding)
fi
patch_mount=()
slots=${STRATA_P_SLOT_COUNT:-128};case $slots in 64|96|128|160|192);;*)exit 2;;esac
keep=${STRATA_W8_PUBLISH_PREFILL:-0};[[ $keep == 0 || $keep == 1 ]];
if [[ $keep == 1 ]];then grep -q STRATA_W8_PUBLISH_PREFILL "$build/context/python/sglang/srt/hardware_backend/npu/moe/w8_paged_layer.py";patch_mount+=(-e STRATA_W8_PUBLISH_PREFILL=1);fi
if [[ -n ${STRATA_W8_SLOT_PLAN:-} ]];then
    test "$slots" = 160; plan=$(realpath "$STRATA_W8_SLOT_PLAN");hash=$(sha256sum "$plan" |cut -d' ' -f1);test "$hash" = "${STRATA_W8_SLOT_PLAN_SHA256:?supply audited plan digest}";test -s "$build/context/python/sglang/srt/hardware_backend/npu/moe/w8_slot_schedule.py"
    patch_mount+=(-v "$plan:/strata-slot-plan.json:ro" -e STRATA_W8_SLOT_PLAN=/strata-slot-plan.json -e STRATA_W8_SLOT_PLAN_SHA256="$hash")
fi
pager=${STRATA_P_EXEC:-device};case $pager in
    device) device_flag=1;;
    ring) test "$mode" = eager;test "$keep" = 0;test -z "${STRATA_W8_SLOT_PLAN:-}";test -s "$build/context/python/sglang/srt/hardware_backend/npu/moe/w8_stage_ring.py";device_flag=0;patch_mount+=(-e STRATA_W8_STAGE_RING=1);;
    *)exit 2;;
esac
wait_attempts=120
if [[ $build == p-graph-build.GW3xe9 && $mode == graph && ${STRATA_W8_GATHER_WAVE:-0} == 1 ]];then wait_attempts=720;fi
if [[ -n ${STRATA_P_COMPILE_CACHE:-} ]];then
    [[ $build == p-graph-build.uS8l4a && $mode == graph && $image == "$(cat "$STRATA_P_COMPILE_CACHE/image.id")" ]]
    [[ $(cat "$STRATA_P_COMPILE_CACHE/source-container") == "$(cat p-device-graph-w8-statefix.rlEYKm/container.txt)" ]]
    patch_mount+=(-v "$STRATA_P_COMPILE_CACHE/triton:/root/.cache/sglang/triton")
    wait_attempts=720
fi
if [[ ${STRATA_W8_GATHER_WAVE:-0} == 1 ]];then
    [[ $build == p-graph-build.GW3xe9 && $device_flag == 1 && $keep == 1 && -n ${STRATA_W8_SLOT_PLAN:-} && ${STRATA_W8_REGISTERED_WAVE:-0} == 0 ]];patch_mount+=(-e STRATA_W8_GATHER_WAVE=1)
fi
if [[ ${STRATA_W8_REGISTERED_WAVE:-0} == 1 ]];then
    [[ $build == p-graph-build.ZSyG9l && $device_flag == 1 && $keep == 1 && -n ${STRATA_W8_SLOT_PLAN:-} ]]
    patch_mount+=(-e STRATA_W8_REGISTERED_WAVE=1)
fi
mkdir "$out/store"
launch=("${docker[@]}" run -d --pull=never --name "$name" --network host -v "$out/store:/strata-store" -e STRATA_W8_PAGED_SLOTS="$slots" -e STRATA_W8_DEVICE_PAGER="$device_flag" --shm-size 8g
        --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager
        --device /dev/devmm_svm --device /dev/hisi_hdc
        --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro
        -v "$migration/models/$variant-canonical:/model:ro" -v "$out:/evidence"
        -v "$(realpath "$(dirname "$0")/b0_observer.py"):/tmp/b0_observer.py:ro"
        "${patch_mount[@]}" --entrypoint /bin/bash "$image")
printf -v argline '%q ' "${cmd[@]}"
printf '%q ' "${launch[@]}" -lc "export PYTHONPATH=/tmp:\$PYTHONPATH; exec $argline" >"$out/launch.sh"
"${launch[@]}" -lc "export PYTHONPATH=/tmp:\$PYTHONPATH; exec $argline" >"$out/container.txt"
monitor_pid=
cleanup() {
    if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
    "${docker[@]}" logs "$name" >"$out/server.log" 2>&1 || true
    "${docker[@]}" inspect "$name" >"$out/container.json" || true
    "${docker[@]}" stop -t 30 "$(cat "$out/container.txt")" >/dev/null || true
    npu-smi info >"$out/npu-after.txt"
    printf '%s\n' "$out"
}
trap cleanup EXIT
[[ $("${docker[@]}" inspect --format '{{.Image}}' "$name") == "$image" ]]
if [[ ${STRATA_P_STARTUP_RECLAIM:-0} == 1 ]];then
    [[ $device_flag == 1 && ( $build == p-graph-build.uS8l4a && $mode == graph || $build == p-graph-build.GW3xe9 || $build == p-graph-build.ZSyG9l && $mode == eager ) ]]
    sudo -n python3 reclaim_startup.py "$out" > "$out/reclaim.log" 2>&1 &
fi
sudo -n python3 "$(dirname "$0")/watch_p_memory.py" "$out" >"$out/sampler.log" 2>&1 &
(
    while true; do
        date -Ins
        "${docker[@]}" stats --no-stream --format '{{.MemUsage}}' "$name"
        "${docker[@]}" top "$name" -eo pid,rss,comm
        npu-smi info | awk '/0000:/ {print}'
        sleep 2
    done
) >"$out/memory-samples.txt" 2>&1 &
monitor_pid=$!
for ((attempt=0; attempt<wait_attempts; attempt++)); do
    if curl -fsS --max-time 3 http://127.0.0.1:18082/health >/dev/null 2>&1; then break; fi
    test "$("${docker[@]}" inspect --format '{{.State.Running}}' "$name")" = true
    sleep 5
done
curl -fsS --max-time 3 http://127.0.0.1:18082/health
npu-smi info >"$out/npu-ready.txt"
sha256sum "$migration/frozen-mixed-domain-1024.json" >"$out/input.sha256"
python3 - "$migration/frozen-mixed-domain-1024.json" "$out/response.json" <<'PY'
import json
import sys
import urllib.request
from pathlib import Path

ids = json.loads(Path(sys.argv[1]).read_text())[0]
out = Path(sys.argv[2]).parent


def generate(filename, max_new_tokens, **inputs):
    body = dict(**inputs, sampling_params=dict(temperature=0, max_new_tokens=max_new_tokens),
                return_logprob=True, top_logprobs_num=5)
    request = urllib.request.Request('http://127.0.0.1:18082/generate', json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=900) as response:
        (out / filename).write_bytes(response.read())


marker = out / 'capture-logits'
marker.touch()
try:
    generate('response.json', 32, input_ids=ids)
finally:
    marker.unlink()
generate('forced-first-token.json', 1, input_ids=ids + [40])
generate('short-response.json', 24,
         text='<|im_start|>user\nWhat is 2 + 2? Reply with only the number.<|im_end|>\n'
              '<|im_start|>assistant\n<think>\n\n</think>\n\n')
PY

if [[ ${P_CHECK_BATCH:-0} == 1 ]]; then
    python3 "$(dirname "$0")/check_candidate_batch.py" "$out" "$(dirname "$0")/b0-eager-w8-statefix.vxbUdO"
fi

if [[ $mode == graph && ${P_CHECK_BATCH:-0} == 1 && ( -n ${STRATA_P_COMPILE_CACHE:-} || ${STRATA_W8_GATHER_WAVE:-0} == 1 ) ]];then
    python3 check_w8_graph_coverage.py "$out" b0-eager-w8-statefix.vxbUdO
fi