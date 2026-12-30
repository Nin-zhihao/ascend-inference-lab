#!/usr/bin/env bash
# 单卡串行运行。独立使用相同的板卡锁，不调用专家分页队列。
set -euo pipefail
cd "$(dirname "$0")"
board=/home/labuser/workspace/strata-w8-55217
migration=/home/labuser/workspace/strata-910b-migration-20261203
image=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
docker=(sudo -n docker)
model=(-v "$migration/models/w8-canonical:/model:ro")
mkdir -p evidence
root=$(mktemp -d "$PWD/evidence/kv.XXXXXXXX")
echo "$root"
"${docker[@]}" run --rm --network none --pull=never "${model[@]}" \
  -v "$migration/project/round2/formal-inputs-242:/dataset:ro" -v "$PWD:/bench:ro" -v "$root:/out" \
  --entrypoint python3 "$image" /bench/benchmark_sessions.py prepare /out
if [[ ${1:-} == prepare ]]; then exit 0; fi
exec 9>>"$board/service-qualification.WXjO1w/v2-board.lock"
if [[ ${1:-} == wait ]]; then flock -x 9; else flock -n 9 || { echo '板卡正由其他队列使用'; exit 75; }; fi
cid= monitor= dir="$root"
cleanup() {
    if [[ -n $cid ]]; then
        "${docker[@]}" logs "$cid" >"$dir/server.log" 2>&1 || true
        "${docker[@]}" stop -t 30 "$cid" >/dev/null
        cid=
    fi
    if [[ -n $monitor ]]; then wait "$monitor" || true; monitor=; fi
    npu-smi info >"$dir/after.txt"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
run_arm() {
    arm=$1
    dir="$root/$arm"
    mkdir "$dir"
    for attempt in {1..12}; do
        npu-smi info >"$dir/before.txt"
        if python3 "$board/check_npu_idle.py" "$dir/before.txt" && \
           [[ -z $(ss -Hlt 'sport = :18082') ]] && \
           awk '/^MemAvailable:/ {if ($2 >= 48*1024*1024) ok=1} END {exit !ok}' /proc/meminfo; then break; fi
        if (( attempt == 12 )); then echo '板卡、端口或主存不可用'; exit 75; fi
        sleep 5
    done
    cap=49152
    if [[ $arm == C ]]; then cap=131072; fi
    cmd=(python3 -u -m sglang.launch_server --model-path /model --quantization modelslim --device npu --dtype bfloat16
         --tp-size 1 --host 127.0.0.1 --port 18082 --max-running-requests 4 --context-length 16384 --max-total-tokens "$cap"
         --max-mamba-cache-size 48 --mamba-ssm-dtype bfloat16 --chunked-prefill-size 4096 --cuda-graph-bs-decode 1 2 3 4
         --disable-cuda-graph-padding --enable-cache-report --stream-interval 1 --decode-log-interval 1 --random-seed 42)
    if [[ $arm == B ]]; then
        cmd+=(--enable-hierarchical-cache --hicache-size 6 --hicache-write-policy write_through
              --hicache-io-backend kernel_ascend --hicache-mem-layout page_first_direct)
    fi
    name="kv-$(basename "$root")-$arm"
    launch=("${docker[@]}" run -d --pull=never --name "$name" --network host --shm-size 8g --ulimit memlock=-1:-1
        --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
        --memory 48g --memory-swap 48g -e ASCEND_RT_VISIBLE_DEVICES=0 -e SGLANG_MAMBA_SSM_DTYPE=bfloat16
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro "${model[@]}" --entrypoint /bin/bash "$image"
        -lc 'exec "$@"' launch "${cmd[@]}")
    printf '%q ' "${launch[@]}" >"$dir/launch.sh"
    cid=$("${launch[@]}")
    echo "$cid" >"$dir/container.txt"
    echo "starting $arm $cid"
    python3 analyze_results.py monitor "$dir" 9>&- >"$dir/monitor.log" 2>&1 &
    monitor=$!
    for attempt in {1..180}; do
        if [[ $("${docker[@]}" inspect -f '{{.State.Running}}' "$cid") != true ]]; then exit 1; fi
        if curl -fs --max-time 3 http://127.0.0.1:18082/health >/dev/null; then break; fi
        sleep 5
    done
    curl -fsS --max-time 3 http://127.0.0.1:18082/health >/dev/null
    "${docker[@]}" logs "$cid" >"$dir/startup.log" 2>&1
    npu-smi info >"$dir/ready.txt"
    python3 analyze_results.py config "$dir"
    python3 -u benchmark_sessions.py "$arm" "$root" | tee "$dir/driver.log"
    cleanup
    python3 analyze_results.py summarize "$root"
}
run_arm A
run_arm B
if python3 analyze_results.py eligible "$root"; then run_arm C; else echo '未满足 C 组回读和正确性条件，详见 summary.json'; fi
trap - EXIT
