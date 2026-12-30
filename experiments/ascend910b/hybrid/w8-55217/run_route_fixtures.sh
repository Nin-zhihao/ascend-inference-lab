#!/usr/bin/env bash
# Stock SGLang eager smoke on x86-lab with a frozen W4 or W8 checkpoint.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
role=${1:?base or candidate}; ref=${2:-}; build=p-eager-build.HEwt1n
[[ $role == base ]] || exit 2
case $role in
base) image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802;;
candidate) image=$(cat "$build/image.id"); test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$image")" = "$(cat "$build/source")";test -s "$ref/g1-result.json";;
*) exit 2;; esac
variant=w8; state_layout=statefix
migration=/home/labuser/workspace/strata-910b-migration-20261203
mode=eager
capture=${W8_CAPTURE_PREFILL:-0}
case $capture in 0) label=route-fixtures;; 1) label=k-prefill;; *) exit 2;; esac
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/$label-$role.XXXXXX)
name="strata-hybrid-$(basename "$out")"
docker=(sudo -n docker)
"${docker[@]}" image inspect "$image" >"$out/image.json"
npu-smi info >"$out/npu-before.txt"
python3 "$(dirname "$0")/check_npu_idle.py" "$out/npu-before.txt"
if ss -Hlt 'sport = :18082' | grep -q .; then
    printf '%s\n' 'Port 18082 is occupied.' >&2
    exit 1
fi
awk '/^MemAvailable:/ { if ($2 >= 48*1024*1024) passed=1 } END { exit !passed }' /proc/meminfo
cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16 --chunked-prefill-size 4096 --disable-radix-cache --disable-cuda-graph --dtype bfloat16 --device npu --random-seed 42 --max-total-tokens 517504 --forward-hooks '[{"name":"route_mode","target_modules":["*logits_processor"],"hook_factory":"route_fixture_hook:mode","config":{"root":"/evidence"}},{"name":"real_routes","target_modules":["*.mlp.experts"],"hook_factory":"route_fixture_hook:route","config":{"root":"/evidence"}}]')
hook=route_fixture_hook.py
if [[ $capture == 1 ]];then
    hook=k_prefill_capture.py
    cmd[-1]='[{"name":"prefill_1k","target_modules":["*.mlp.experts"],"hook_factory":"k_prefill_capture:route","config":{"root":"/evidence"}}]'
fi
extra=(); if [[ $role == candidate ]]; then mkdir "$out/store"; extra=(-e STRATA_W8_PAGED_SLOTS=128 -v "$out/store:/strata-store" -v "$(realpath "$ref"):/g1-base:ro"); fi
launch=("${docker[@]}" run -d --pull=never --name "$name" --network host --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$migration/models/w8-canonical:/model:ro" -v "$out:/evidence" -v "$PWD/$hook:/tmp/$hook:ro" "${extra[@]}" --entrypoint /bin/bash "$image")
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
for ((attempt=0; attempt<120; attempt++)); do
    if curl -fsS --max-time 3 http://127.0.0.1:18082/health >/dev/null 2>&1; then break; fi
    test "$("${docker[@]}" inspect --format '{{.State.Running}}' "$name")" = true
    sleep 5
done
curl -fsS --max-time 3 http://127.0.0.1:18082/health
npu-smi info >"$out/npu-ready.txt"
if [[ $capture == 1 ]];then
    python3 k_prefill_capture.py "$migration/frozen-mixed-domain-1024.json" "$out" b0-eager-w8-statefix.vxbUdO/response.json
    exit 0
fi
sha256sum route-freeze.RAtUN2/route-inputs.json route_fixture_hook.py capture_route_fixtures.py > "$out/source.sha256"
python3 capture_route_fixtures.py route-freeze.RAtUN2/route-inputs.json "$out"

# Isolate long policy traces from frozen short cost fixtures and the formal G1 suite.
# Retain a diagnostic failure without discarding already verified short fixtures.
if python3 capture_rebalance.py route-freeze.RAtUN2/route-inputs.json "$out" > "$out/rebalance-capture.log" 2>&1;then
    if python3 replay_global_rebalance.py "$out/rebalance" "$out/rebalance/report.json" >> "$out/rebalance-capture.log" 2>&1;then echo 0 > "$out/rebalance-exit";else echo "$?" > "$out/rebalance-exit";fi
else echo "$?" > "$out/rebalance-exit";fi
