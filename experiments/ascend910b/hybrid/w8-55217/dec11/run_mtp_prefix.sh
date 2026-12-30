#!/usr/bin/env bash
# Stock SGLang eager smoke on x86-lab with a frozen W4 or W8 checkpoint.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
mode=eager; case $mode in eager|graph);;*)exit 2;;esac
image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
variant=w8; state_layout=statefix
migration=/home/labuser/workspace/strata-910b-migration-20261203
out=$(mktemp -d /home/labuser/workspace/strata-w8-55217/mtp2-prefix-diagnostic.XXXXXX)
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
cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --host 127.0.0.1 --port 18082 --tp-size 1 --max-running-requests 16 --chunked-prefill-size 4096 --disable-radix-cache --disable-cuda-graph --dtype bfloat16 --device npu --random-seed 42 --max-total-tokens 517504 --decode-log-interval 1)
cmd+=(--speculative-algorithm NEXTN --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 --speculative-draft-model-quantization unquant)
if [[ $mode == graph ]];then
    filtered=();for arg in "${cmd[@]}";do [[ $arg == --disable-cuda-graph ]] || filtered+=("$arg");done
    cmd=("${filtered[@]}" --cuda-graph-bs-decode {1..16} --disable-cuda-graph-padding)
fi
sub=/sgl-workspace/sglang/python/sglang/srt/speculative
rev=8993f790be4cb25a955d90c9cde6882d2dcddb99
mkdir "$out/probe"
for f in eagle_utils.py spec_utils.py;do git -C sglang show "$rev:python/sglang/srt/speculative/$f" > "$out/probe/$f";done
python3 make_mtp_trace.py "$out/probe";sha256sum "$out/probe/"*.py strata_mtp_trace.py mtp_prefix_diagnostic.py > "$out/probe.sha256"
extra=(-v "$out/probe/eagle_utils.py:$sub/eagle_utils.py:ro" -v "$out/probe/spec_utils.py:$sub/spec_utils.py:ro" -v "$PWD/strata_mtp_trace.py:/tmp/strata_mtp_trace.py:ro")
launch=("${docker[@]}" run "${extra[@]}" -d --pull=never --name "$name" --network host --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$migration/models/w8-canonical:/model:ro" -v "$out:/evidence" --entrypoint /bin/bash "$image")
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
python3 mtp_prefix_diagnostic.py "$out" "$migration/frozen-mixed-domain-1024.json" b0-eager-w8-statefix.vxbUdO
