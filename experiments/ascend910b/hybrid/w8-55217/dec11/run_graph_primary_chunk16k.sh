#!/usr/bin/env bash
# Stock SGLang eager smoke on x86-lab with a frozen W4 or W8 checkpoint.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
role=${1:?base or candidate}; ref=${2:?verified G1 candidate};build=p-eager-build.HEwt1n
[[ $ref =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ ]];python3 - "$ref" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);assert json.loads((r/'paired-verification.json').read_text())['passed'] and json.loads((r/'identity-audit.json').read_text())['image']==Path('p-eager-build.HEwt1n/image.id').read_text().strip()
PY
if [[ $role == base && ${W8_SERVICE_SCOPE:-screen} == screen ]];then
    if ! bash run_k_prefill_stages.sh;then echo 'CPU arithmetic stage probe did not finish; see retained evidence.' >&2;fi
    if ! bash retry_registered_graph.sh retry-preflight;then echo 'Registered graph admission retry incomplete; see evidence.' >&2;fi
    if ! bash run_registered_wave_ab.sh;then echo 'Registered prefill comparison did not finish; see retained evidence.' >&2;fi
    if ! bash run_same_c8.sh;then echo 'Early matched C8 screen incomplete; see per-arm records.' >&2;fi
fi
if [[ $role == candidate && ${W8_SERVICE_SCOPE:-screen} == screen && -s same-c8.IxojgZ/recovered-base.json ]];then
    if ! bash run_same_c8.sh resume-audit;then echo 'Repaired C8 comparison incomplete; see per-arm records.' >&2;fi
fi
if [[ $role == base && ${W8_RESUME_BASE:-} == screen-base.FwEkGB && ${W8_SERVICE_SCOPE:-screen} == screen ]];then
    if ! bash qualify_bulk_g1.sh;then echo 'Registered prefill G1 incomplete; see per-case evidence.' >&2;fi
    if ! bash qualify_g5_eager.sh;then echo 'Eager reliability run incomplete; see G5 evidence.' >&2;fi
fi
case $role in
base) image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802;;
candidate) image=$(cat "$build/image.id");;
cpu-cal)
    [[ ${W8_SERVICE_SCOPE:-} == concurrency-ladder ]]
    image=$(cat k-w8-build.IfxwJL/image.id)
    [[ $image == sha256:4e9dce26595b90e8b4538863619401599fab5aa71e720a9104ac7353fd56b632 ]]
    python3 -c 'import json; from pathlib import Path; p=Path("k-cal-g1.E8Y6iw"); r=Path((p/"run").read_text().strip()); assert json.loads((p/"paired-verification.json").read_text())["passed"] and json.loads((r/"container.json").read_text())[0]["Image"]==Path("k-w8-build.IfxwJL/image.id").read_text().strip()'
    ;;
ring) [[ ${W8_SERVICE_SCOPE:-} == same-c8 || ${W8_SERVICE_SCOPE:-} == concurrency-ladder ]]; image=$(cat p-graph-build.T9dSBp/image.id)
    python3 -c 'import json;from pathlib import Path; q=Path("service-qualification.WXjO1w");v=json.loads((q/"ring-prefix.json").read_text());assert v["prefix_match"]==32 and v["all_comparable_logits_in_tolerance"];assert json.loads((q/"ring-smoke-result.json").read_text())["whole_model_layers"]==40'
    ;;
mapped-eager|bulk-eager|gather-eager)
    [[ ${W8_SERVICE_SCOPE:-} == same-c8 || ${W8_SERVICE_SCOPE:-} == profile-wave ]]; image=$(cat p-graph-build.uS8l4a/image.id)
    if [[ $role == gather-eager ]];then image=$(cat p-graph-build.GW3xe9/image.id);fi
    if [[ $role == bulk-eager ]];then image=$(cat p-graph-build.ZSyG9l/image.id);fi
    ;;
h-cal)
    [[ ${W8_SERVICE_SCOPE:-} == concurrency-ladder ]];image=$(cat h-w8-build.Z5mZgb/image.id)
    test "$image" = sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a
    ;;
graph-base|graph-mapped|graph-gather)
    [[ ${W8_SERVICE_SCOPE:-} == primary-screen ]]; image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
    if [[ $role == graph-gather ]];then image=$(cat p-graph-build.GW3xe9/image.id);fi
    if [[ $role == graph-mapped ]];then image=$(cat p-graph-build.uS8l4a/image.id);fi
    ;;
*) exit 2;; esac
variant=w8; state_layout=statefix
migration=/home/labuser/workspace/strata-910b-migration-20261203
mode=eager
scope=${W8_SERVICE_SCOPE:-screen};case $scope in primary-screen|screen|formal|same-c8|soak|concurrency-ladder|profile-wave|capacity-anchor|capacity-scan);;*)exit 2;;esac
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/$scope-$role.XXXXXX)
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
cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16 --chunked-prefill-size 16384 --mem-fraction-static 0.7731040624999999 --disable-radix-cache --disable-cuda-graph --dtype bfloat16 --device npu --random-seed 42 --max-total-tokens 517504 --decode-log-interval 1)
if [[ $scope == capacity-anchor || $scope == capacity-scan ]];then
    [[ $role == base || $role == candidate ]];for ((i=0;i<${#cmd[@]};i++));do if [[ ${cmd[i]} == --max-running-requests ]];then cmd[i+1]=32;fi;done;cmd+=(--enable-metrics)
fi
extra=(); if [[ $role == candidate ]]; then mkdir "$out/store"; extra=(-e STRATA_W8_PAGED_SLOTS=128 -v "$out/store:/strata-store"); fi
if [[ $role == h-cal ]];then
    policy=$(realpath causal-cold-routes.json); sha=fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a; test "$(sha256sum "$policy" | cut -d' ' -f1)" = "$sha"
    mkdir "$out/store";extra=(-v "$out/store:/strata-store" -v "$policy:/strata-policy.json:ro" -e STRATA_W8_HYBRID_SLOTS=128 -e STRATA_H_POLICY=H -e STRATA_H_RETURN=H1 -e STRATA_H_PLACEMENT_SHA256="$sha" -e STRATA_K_ROUTER_INPUT=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_NATIVE_SWIGLU=1 -e STRATA_H_NATIVE_JOINT=1)
fi
if [[ $role == cpu-cal ]];then
    policy=$(realpath causal-cold-routes.json)
    [[ $(sha256sum "$policy" | cut -d' ' -f1) == fc7c8657c0705e02a46e3a25f169677f1ac2b8cf74b66a8a2bc3f7b8d87dfc2a ]]
    extra=(-e STRATA_W8_CPU_SLOTS=128 -e STRATA_K_NATIVE_SWIGLU=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_ROUTER_INPUT=1 -v "$policy:/strata-policy.json:ro")
fi
if [[ $role == ring ]];then
    mkdir "$out/store";extra=(-e STRATA_W8_PAGED_SLOTS=128 -e STRATA_W8_STAGE_RING=1 -e STRATA_W8_DEVICE_PAGER=0 -v "$out/store:/strata-store")
fi
if [[ $role == graph-base || $role == graph-mapped || $role == graph-gather ]];then
    filtered=();for arg in "${cmd[@]}";do [[ $arg == --disable-cuda-graph ]] || filtered+=("$arg");done
    cmd=("${filtered[@]}" --cuda-graph-bs-decode {1..16} --disable-cuda-graph-padding)
    if [[ $role == graph-mapped || $role == graph-gather ]];then
        q=service-qualification.WXjO1w; tag=graph-reclaim-admission; if [[ -s $q/graph-reclaim-capture.started ]];then tag=graph-reclaim-capture;fi;v=$(cat "$q/$tag.started");test "$(cat "$v/exit")" = 0;test -s "$v/graph.json"
        plan=$(realpath host-budget.2nejYv/plan.json);sha=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f;test "$(sha256sum "$plan" |cut -d' ' -f1)" = "$sha"
        graph_ext=(-v "$PWD/graph-compile-cache.BeQQjs/triton:/root/.cache/sglang/triton");if [[ $role == graph-gather ]];then
            gg=$(cat "$q/gather-graph.started");test -s "$gg/smoke.ok";graph_ext=(-v "$PWD/$gg/triton:/root/.cache/sglang/triton" -e STRATA_W8_GATHER_WAVE=1)
        fi
        mkdir "$out/store";extra=("${graph_ext[@]}" -v "$out/store:/strata-store" -v "$plan:/strata-slot-plan.json:ro" -e STRATA_W8_PAGED_SLOTS=160 -e STRATA_W8_SLOT_PLAN=/strata-slot-plan.json -e STRATA_W8_SLOT_PLAN_SHA256="$sha" -e STRATA_W8_DEVICE_PAGER=1 -e STRATA_W8_PUBLISH_PREFILL=1)
    fi
fi
if [[ $role == mapped-eager || $role == bulk-eager || $role == gather-eager ]];then
    plan=$(realpath host-budget.2nejYv/plan.json);sha=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f;test "$(sha256sum "$plan" |cut -d' ' -f1)" = "$sha"
    mkdir "$out/store";extra=(-v "$out/store:/strata-store" -v "$plan:/strata-slot-plan.json:ro" -e STRATA_W8_PAGED_SLOTS=160 -e STRATA_W8_SLOT_PLAN=/strata-slot-plan.json -e STRATA_W8_SLOT_PLAN_SHA256="$sha" -e STRATA_W8_DEVICE_PAGER=1 -e STRATA_W8_PUBLISH_PREFILL=1)
    if [[ $role == gather-eager ]];then extra+=(-e STRATA_W8_GATHER_WAVE=1);fi
    if [[ $role == bulk-eager ]];then extra+=(-e STRATA_W8_REGISTERED_WAVE=1);fi
fi
if [[ $scope == soak ]];then
    [[ $role == candidate && $image == sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810 ]]
    cmd+=(--forward-hooks '[{"name":"stability_allocator","target_modules":["*logits_processor"],"hook_factory":"stability_observer:observe","config":{"root":"/evidence"}}]')
    extra+=(-v "$PWD/stability_observer.py:/tmp/stability_observer.py:ro")
fi
launch=("${docker[@]}" run -d --pull=never --name "$name" --network host --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$migration/models/w8-canonical:/model:ro" -v "$out:/evidence" "${extra[@]}" --entrypoint /bin/bash "$image")
printf -v argline '%q ' "${cmd[@]}"
printf '%q ' "${launch[@]}" -lc "export PYTHONPATH=/tmp:\$PYTHONPATH; exec $argline" >"$out/launch.sh"
"${launch[@]}" -lc "export PYTHONPATH=/tmp:\$PYTHONPATH; exec $argline" >"$out/container.txt"
monitor_pid=
cleanup() {
    if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
    "${docker[@]}" logs "$name" >"$out/server.log" 2>&1 || true
    "${docker[@]}" inspect "$name" >"$out/container.json" || true
    "${docker[@]}" stop -t 30 "$(cat "$out/container.txt")" >/dev/null || true
    if [[ $scope == soak ]];then "${docker[@]}" inspect "$name" > "$out/container-poststop.json";fi
    npu-smi info >"$out/npu-after.txt"
    printf '%s\n' "$out"
}
trap cleanup EXIT
[[ $("${docker[@]}" inspect --format '{{.Image}}' "$name") == "$image" ]]
if [[ $role == graph-gather || $role == graph-mapped || $role == mapped-eager || $role == bulk-eager || $role == gather-eager ]];then sudo -n python3 reclaim_startup.py "$out" > "$out/reclaim.log" 2>&1 & fi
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
wait_attempts=120; if [[ $role == cpu-cal ]];then wait_attempts=360;fi; if [[ $role == graph-mapped || $role == graph-gather ]];then wait_attempts=720;fi
for ((attempt=0; attempt<wait_attempts; attempt++)); do
    if curl -fsS --max-time 3 http://127.0.0.1:18082/health >/dev/null 2>&1; then break; fi
    test "$("${docker[@]}" inspect --format '{{.State.Running}}' "$name")" = true
    sleep 5
done
curl -fsS --max-time 3 http://127.0.0.1:18082/health
npu-smi info >"$out/npu-ready.txt"
dataset="$migration/project/round2/formal-inputs-242"
if [[ $scope == soak ]];then
    sha256sum run_w8_soak.py stability_observer.py w8_service_cell.py audit_w8_soak.py > "$out/soak-sources.sha256"
    python3 run_w8_soak.py "$dataset" "$out" > "$out/driver.log" 2>&1
    read -r since until < <(python3 -c 'import json,sys;from datetime import datetime,timezone;v=json.load(open(sys.argv[1]));print(*[datetime.fromtimestamp(v[k],timezone.utc).isoformat() for k in ("start","end")])' "$out/soak-window.json")
    "${docker[@]}" logs --since "$since" --until "$until" "$name" > "$out/stability-window.log" 2>&1
    exit 0
fi
if [[ $scope == capacity-anchor || $scope == capacity-scan ]];then
    sizes=(4);if [[ $scope == capacity-scan ]];then sizes=(4 1 2 6 8 12 16 24 32);fi
    for c in "${sizes[@]}";do python3 g4_capacity_cell.py "$dataset" "$out/cells/8192-1024-c$c" "$c" "$name" >> "$out/cells.log" 2>&1;done;exit 0
fi
if [[ $scope == profile-wave ]];then
    [[ $role == mapped-eager || $role == bulk-eager || $role == gather-eager ]];python3 profile_registered_service.py "$out" "$role" > "$out/profile.log" 2>&1;exit 0
fi
if [[ $scope == same-c8 ]];then
    python3 w8_service_cell.py "$dataset" "$out/cells/1024-128-c8" "$name" 1024 8 --domain mixed-domain --quick-output 128 > "$out/cells.log" 2>&1
    exit 0
fi
if [[ $scope == concurrency-ladder ]];then
    [[ $role == base || $role == candidate || $role == ring || $role == cpu-cal || $role == h-cal || $role == graph-base || $role == graph-gather ]];for c in 4 8 16;do
        python3 w8_service_cell.py "$dataset" "$out/cells/1024-128-c$c" "$name" 1024 "$c" --domain mixed-domain --quick-output 128 >> "$out/cells.log" 2>&1
    done
    exit 0
fi
if [[ $scope == primary-screen ]];then
    [[ $role == graph-base || $role == graph-gather ]]
    for length in 8192 16384;do
        for c in 16 8;do
            python3 w8_service_cell.py "$dataset" "$out/cells/$length-1024-c$c" "$name" "$length" "$c" --domain mixed-domain --quick-output 1024 >> "$out/cells.log" 2>&1
        done
    done
    exit 0
fi
if [[ $scope == formal ]];then
    for domain in mixed-domain same-domain;do for length in 8192 16384 1024 2048 4096 32768;do for c in 8 16 1 2 4;do
        python3 w8_service_cell.py "$dataset" "$out/cells/$domain/$length-c$c" "$name" "$length" "$c" --domain "$domain" >> "$out/cells.log" 2>&1
    done;done;done
    exit 0
fi
# Prioritize C8/C16 and preserve every failing cell; no formal gate is inferred.
for row in '1024 128 8' '1024 128 16' '256 256 1' '256 256 4' '1024 128 1' '1024 128 4' '4096 256 4' '4096 256 8' '4096 256 16' '8192 1024 8' '8192 1024 16' '16384 1024 8' '16384 1024 16';do
    read -r n o c <<< "$row"
    if [[ $role == base && ${W8_RESUME_BASE:-} == screen-base.FwEkGB ]];then
        disposition=$(python3 screen_checkpoint.py "$W8_RESUME_BASE" "$n-$o-c$c")
        if [[ $disposition == reuse ]];then
            mkdir -p "$out/cells";ln -s "$(realpath "$W8_RESUME_BASE/cells/$n-$o-c$c")" "$out/cells/$n-$o-c$c"
            echo "$n-$o-c$c $W8_RESUME_BASE" >> "$out/reused-cells";continue
        fi
    fi
    python3 w8_service_cell.py "$dataset" "$out/cells/$n-$o-c$c" "$name" "$n" "$c" --domain mixed-domain --quick-output "$o" >> "$out/cells.log" 2>&1
done
