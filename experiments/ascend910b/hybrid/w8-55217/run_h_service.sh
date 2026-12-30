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
[[ $(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.backend"}}' "$image") == hybrid_single_slots ]]
if [[ ${STRATA_H_NATIVE_JOINT:-0} == 1 ]];then
    [[ ( $build == h-w8-build.3vhvjM && $(cat "$build/source") == aa5bf0f86510d65c7be0d4b3824fbedf99bc46b5 ) || ( $build == h-w8-build.Z5mZgb && $(cat "$build/source") == 37fc593ae2a91565d03d97894bde14e066f51680 ) ]]
else
if bash run_ordered_g2.sh;then :;else echo 'Ordered-batch G2 retained a failed comparison; do not promote.' >&2;fi
# Candidate-independent 48 GiB fallback is admitted only after the actual
# mapped-bank reserve failure is verified. H continues after any recorded outcome.
if bash recover_host_budget.sh;then :;else echo 'Host-budget mapped candidate failed; retain its independent report.' >&2;fi
if bash qualify_ring_smoke.sh;then :;else echo 'Pinned ring service screening failed; H remains an independent candidate.' >&2;fi
fi
migration=/home/labuser/workspace/strata-910b-migration-20261203
mode=eager
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/h-eager-$variant-$state_layout.XXXXXX)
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
    # Eager hooks perform host IO inside forward; leave them out of capture.
    cmd=("${cmd[@]:0:${#cmd[@]}-4}")
    graph_cmd=()
    for arg in "${cmd[@]}"; do [[ "$arg" == --disable-cuda-graph ]] || graph_cmd+=("$arg"); done
    cmd=("${graph_cmd[@]}" --cuda-graph-bs-decode {1..16} --disable-cuda-graph-padding --decode-log-interval 1)
fi
placement=$(realpath "${STRATA_H_PLACEMENT:?frozen ranking required}"); placement_sha=$(sha256sum "$placement" | cut -d' ' -f1); [[ $placement_sha == "${STRATA_H_PLACEMENT_SHA256:?supply audited placement hash}" ]]; patch_mount=(-v "$placement:/strata-policy.json:ro" -e STRATA_H_PLACEMENT_SHA256="$placement_sha");policy=${STRATA_H_POLICY:?must select P, H or auto}; ret=${STRATA_H_RETURN:?must select H0-H3}
if [[ ${STRATA_H_CALIBRATED:-0} == 1 ]];then
    [[ $image == sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a && ${STRATA_H_NATIVE_JOINT:-0} == 1 && $policy == H && $ret == H1 ]];patch_mount+=(-e STRATA_K_ROUTER_INPUT=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_NATIVE_SWIGLU=1)
fi
if [[ ${STRATA_H_NATIVE_JOINT:-0} == 1 ]];then patch_mount+=(-e STRATA_H_NATIVE_JOINT=1);fi
case "$ret" in H0|H1|H2|H3) ;; *) exit 2 ;; esac
case "$policy" in P|H) ;; auto) cost=$(realpath "${STRATA_H_COST_FILE:?missing cost table}"); hash=$(sha256sum "$cost" | cut -d' ' -f1); [[ $hash == "${STRATA_H_COST_SHA256:?supply audited frozen digest}" ]];patch_mount+=(-v "$cost:/strata-cost.json:ro" -e STRATA_H_COST_SHA256="$hash");; *) exit 2 ;; esac
if [[ $policy == auto ]];then
    python3 - "$cost" "$image" "$(cat "$build/source")" "$placement_sha" "$ret" <<'PY'
import json,sys
from pathlib import Path
c=json.loads(Path(sys.argv[1]).read_text());assert [c[k] for k in ('image_sha','source_sha','placement_sha','return_mode')]==sys.argv[2:], 'selector was measured on a different engine or placement'
assert c['table'] and c['split']=='tune' and c['workers']==4 and c['slots']==128 and c['backend']=='acl_sync_mmap'
PY
fi
mkdir "$out/store"; df --output=avail -B1 "$out/store" | tail -1 | awk '{ exit !($1 > 40*1024*1024*1024) }'
launch=("${docker[@]}" run -d --pull=never --name "$name" --network host -v "$out/store:/strata-store" -e STRATA_W8_HYBRID_SLOTS=128 -e STRATA_H_POLICY="$policy" -e STRATA_H_RETURN="$ret" --shm-size 8g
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
    with urllib.request.urlopen(request, timeout=1800) as response:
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
