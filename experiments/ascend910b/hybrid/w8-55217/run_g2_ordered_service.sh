#!/usr/bin/env bash
# Stock SGLang eager smoke on x86-lab with a frozen W4 or W8 checkpoint.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
# Retry a tooling-only ring probe failure from a different branch's fixture API.
# Limit to the first upcoming candidate start, before creating any service container.
if [[ ${1:-} == candidate && ${2:-} == g1-candidate.3hVkQW && -f g2-series.mvC6Tw/ring.exit && ! -e g2-series.mvC6Tw/ring-retry.started ]] && grep -q "EagerSlots.*has no attribute.*install_at" eager-ring.2dvskZ/stderr;then
    date -Ins > g2-series.mvC6Tw/ring-retry.started
    if bash run_eager_ring_ab.sh > g2-series.mvC6Tw/ring-retry.log 2>&1;then echo 0 > g2-series.mvC6Tw/ring-retry.exit;else echo "$?" > g2-series.mvC6Tw/ring-retry.exit;fi
fi
q=service-qualification.WXjO1w
if [[ ! -e "$q/split-oracle.started" && -s k-eager-w8-statefix.MerY7R/free-prefix.json ]];then
    date -Ins > "$q/split-oracle.started"
    if bash run_k_split_oracle.sh > "$q/split-oracle.log" 2>&1;then echo 0 > "$q/split-oracle.exit";else echo "$?" > "$q/split-oracle.exit";fi
fi
role=${1:?base or candidate}; ref=${2:-}; build=p-eager-build.HEwt1n
case $role in
base) image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802;;
candidate) image=$(cat "$build/image.id"); test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$image")" = "$(cat "$build/source")";;
*) exit 2;; esac
variant=w8; state_layout=statefix
migration=/home/labuser/workspace/strata-910b-migration-20261203
mode=eager
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/g2-ordered-$role.XXXXXX)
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
cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16 --decode-log-interval 1 --chunked-prefill-size 4096 --disable-radix-cache --disable-cuda-graph --dtype bfloat16 --device npu --random-seed 42 --max-total-tokens 517504 --forward-hooks '[{"name":"w8_g2","target_modules":["*logits_processor"],"hook_factory":"g2_observer:pools","config":{"root":"/evidence"}},{"name":"expert_physical","target_modules":["*.mlp.experts"],"hook_factory":"g2_observer:experts","config":{"root":"/evidence"}}]')
extra=(); if [[ $role == candidate ]]; then mkdir "$out/store"; extra=(-e STRATA_W8_PAGED_SLOTS=128 -v "$out/store:/strata-store"); fi
launch=("${docker[@]}" run -d --pull=never --name "$name" --network host --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$migration/models/w8-canonical:/model:ro" -v "$out:/evidence" -v "$PWD/g2_ordered_observer.py:/tmp/g2_observer.py:ro" -v "$PWD/w8_worker_origins.py:/tmp/w8_worker_origins.py:ro" "${extra[@]}" --entrypoint /bin/bash "$image")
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
sudo -n python3 "$(dirname "$0")/g2_host_residency.py" "$out" >"$out/process-memory.log" 2>&1 &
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
# Independent API parity check after the measured window so it cannot warm G2.
python3 g2_ordered_window.py "$out" "$migration/project/round2/formal-inputs-242/mixed-domain-1024.json"

if python3 check_stream_api.py "$out" "$migration/project/round2/formal-inputs-242/mixed-domain-1024.json" >"$out/stream-api.log" 2>&1;then echo 0 > "$out/stream-api.exit";else echo "$?" > "$out/stream-api.exit";fi
