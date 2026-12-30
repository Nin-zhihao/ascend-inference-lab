#!/usr/bin/env bash
# Stock SGLang eager smoke on x86-lab with a frozen W4 or W8 checkpoint.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
role=${1:?base or candidate}; ref=${2:-}; build=p-eager-build.HEwt1n
variant_impl=${W8_G1_IMPL:-sync}
case $variant_impl in
sync);;
graph-mapped|graph-gather) if [[ $role == candidate ]];then [[ $ref =~ ^g1-base\.[a-zA-Z0-9]{6}$ ]];build=p-graph-build.uS8l4a;if [[ $variant_impl == graph-gather ]];then build=p-graph-build.GW3xe9;fi;fi;;
h-cal) [[ $role == candidate && $ref == g1-base.RV1mIk ]];build=h-w8-build.Z5mZgb;;
cpu-cal) [[ $role == candidate && $ref == g1-base.RV1mIk ]];build=k-w8-build.IfxwJL;;
bulk) [[ $role == candidate && $ref == g1-base.RV1mIk ]];build=p-graph-build.ZSyG9l;;
*)exit 2;;esac
case $role in
base) image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802;;
candidate) image=$(cat "$build/image.id"); test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$image")" = "$(cat "$build/source")";test -s "$ref/g1-result.json";;
*) exit 2;; esac
variant=w8; state_layout=statefix
migration=/home/labuser/workspace/strata-910b-migration-20261203
mode=eager
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/g1-$role.XXXXXX)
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
cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16 --chunked-prefill-size 4096 --disable-radix-cache --disable-cuda-graph --dtype bfloat16 --device npu --random-seed 42 --max-total-tokens 517504 --forward-hooks '[{"name":"w8_g1","target_modules":["*logits_processor"],"hook_factory":"g1_observer:capture","config":{}}]')
extra=(); if [[ $role == candidate ]]; then mkdir "$out/store"; extra=(-e STRATA_W8_PAGED_SLOTS=128 -v "$out/store:/strata-store" -v "$(realpath "$ref"):/g1-base:ro"); fi
if [[ $variant_impl == h-cal ]];then
    test "$image" = sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a
    policy=$(realpath causal-cold-routes.json); sha=fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a; test "$(sha256sum "$policy"|cut -d' ' -f1)" = "$sha"
    extra=(-v "$out/store:/strata-store" -v "$policy:/strata-policy.json:ro" -v "$(realpath "$ref"):/g1-base:ro" -e STRATA_W8_HYBRID_SLOTS=128 -e STRATA_H_POLICY=H -e STRATA_H_RETURN=H1 -e STRATA_H_PLACEMENT_SHA256="$sha" -e STRATA_K_ROUTER_INPUT=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_NATIVE_SWIGLU=1 -e STRATA_H_NATIVE_JOINT=1)
fi
if [[ $variant_impl == cpu-cal ]];then
    test "$image" = sha256:4e9dce26595b90e8b4538863619401599fab5aa71e720a9104ac7353fd56b632;policy=$(realpath causal-cold-routes.json);test "$(sha256sum "$policy"|cut -d' ' -f1)" = fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a
    extra=(-e STRATA_W8_CPU_SLOTS=128 -e STRATA_K_ROUTER_INPUT=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_NATIVE_SWIGLU=1 -v "$policy:/strata-policy.json:ro" -v "$(realpath "$ref"):/g1-base:ro")
fi
if [[ $variant_impl == bulk ]];then
    test "$image" = sha256:c0e3fb4bc383af48ac4b264016e0f97423b33d71b9accd9d8586f5b4bf4fb8a5
    plan=$(realpath host-budget.2nejYv/plan.json);sha=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f;test "$(sha256sum "$plan" |cut -d' ' -f1)" = "$sha"
    extra=(-e STRATA_W8_PAGED_SLOTS=160 -v "$out/store:/strata-store" -v "$(realpath "$ref"):/g1-base:ro" -v "$plan:/strata-slot-plan.json:ro" -e STRATA_W8_SLOT_PLAN=/strata-slot-plan.json -e STRATA_W8_SLOT_PLAN_SHA256="$sha" -e STRATA_W8_DEVICE_PAGER=1 -e STRATA_W8_PUBLISH_PREFILL=1 -e STRATA_W8_REGISTERED_WAVE=1)
fi
if [[ $variant_impl == graph-* ]];then
    cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16 --chunked-prefill-size 4096 --disable-radix-cache --dtype bfloat16 --device npu --random-seed 42 --max-total-tokens 517504 --cuda-graph-bs-decode {1..16} --disable-cuda-graph-padding --decode-log-interval 1)
    tp=/sgl-workspace/sglang/python/sglang/srt/managers/tp_worker.py
    expected=49e4fb2aadc66cd67b09adbb74d3ccdaf93496ac7e7539f1cfdfa228c6a608e7
    test "$(sudo -n docker run --rm --pull=never --network none --entrypoint sha256sum "$image" "$tp" |cut -d' ' -f1)" = "$expected"
    python3 make_graph_g1_probe.py sglang/python/sglang/srt/managers/tp_worker.py "$out/tp_worker.py";sha256sum "$out/tp_worker.py" w8_graph_logits.py > "$out/g1-graph-probe.sha256"
    extra=(-v "$out/tp_worker.py:$tp:ro" -v "$PWD/w8_graph_logits.py:/tmp/w8_graph_logits.py:ro")
    if [[ $role == candidate ]];then
        plan=$(realpath host-budget.2nejYv/plan.json);sha=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f;test "$(sha256sum "$plan" |cut -d' ' -f1)" = "$sha"
        if [[ $variant_impl == graph-gather ]];then
            [[ $image == sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc ]]
            extra+=(-e STRATA_W8_GATHER_WAVE=1)
        fi
        extra+=(-e STRATA_W8_PAGED_SLOTS=160 -v "$out/store:/strata-store" -v "$(realpath "$ref"):/g1-base:ro" -v "$plan:/strata-slot-plan.json:ro" -v "$PWD/graph-compile-cache.BeQQjs/triton:/root/.cache/sglang/triton" -e STRATA_W8_SLOT_PLAN=/strata-slot-plan.json -e STRATA_W8_SLOT_PLAN_SHA256="$sha" -e STRATA_W8_DEVICE_PAGER=1 -e STRATA_W8_PUBLISH_PREFILL=1)
    fi
fi
launch=("${docker[@]}" run -d --pull=never --name "$name" --network host --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$migration/models/w8-canonical:/model:ro" -v "$out:/evidence" -v "$PWD/g1_observer.py:/tmp/g1_observer.py:ro" "${extra[@]}" --entrypoint /bin/bash "$image")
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
if [[ $variant_impl == bulk || ( $variant_impl == graph-* && $role == candidate ) ]];then sudo -n python3 reclaim_startup.py "$out" > "$out/reclaim.log" 2>&1 & fi
sudo -n python3 "$(dirname "$0")/watch_host_cpu.py" "$out" >"$out/host-cpu-monitor.log" 2>&1 &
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
attempts=120;if [[ $variant_impl == graph-* ]];then attempts=720;fi;if [[ $variant_impl == bulk ]];then attempts=240;fi
for ((attempt=0; attempt<attempts; attempt++)); do
    if curl -fsS --max-time 3 http://127.0.0.1:18082/health >/dev/null 2>&1; then break; fi
    test "$("${docker[@]}" inspect --format '{{.State.Running}}' "$name")" = true
    sleep 5
done
curl -fsS --max-time 3 http://127.0.0.1:18082/health
npu-smi info >"$out/npu-ready.txt"
sha256sum g1-frozen.json g1_driver.py g1_observer.py > "$out/g1-source.sha256"
python3 g1_driver.py "$role" "$out" ${ref:+"$ref"} --limit "${G1_LIMIT:-300}" > "$out/driver.log" 2>&1
