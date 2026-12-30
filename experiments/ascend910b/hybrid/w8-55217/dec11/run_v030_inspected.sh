#!/usr/bin/env bash
# Actual tested v0.30 inspector configuration; same-device W8 reference.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
mode=${1:?eager, graph-only, or graph-mtp}; case $mode in eager|graph-only|graph-mtp);;*)exit 2;;esac
out=$(mktemp -d "g6-v030-inspected-$mode.XXXXXX");echo "$out";name="strata-$out"
img=${STRATA_G6_LOCAL_IMG:?missing inspected image}
root=/home/labuser/workspace/strata-910b-migration-20261203
index=$(realpath "$root/models/w8-canonical/quant_model_weights.safetensors.index.json");test "$(sha256sum "$index" | cut -d' ' -f1)" = 375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038
awk '/^MemAvailable:/ {exit !($2>=48*1024*1024)}' /proc/meminfo
test "$(sudo -n docker image inspect --format '{{.Id}}' "$img")" = "$img";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"; if ss -Hlt 'sport = :18082'|grep -q .;then exit 2;fi
cmd=(vllm serve /model --host 127.0.0.1 --port 18082 --served-model-name /model --tensor-parallel-size 1 --quantization ascend --max-model-len 65536 --max-num-seqs 16 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --cudagraph-metrics --seed 42)
cmd+=(--additional-config '{"enable_cpu_binding":true}')
if [[ $mode == eager ]];then cmd+=(--enforce-eager);elif [[ $mode == graph-only ]];then
  cfg=$(python3 -c 'import json;print(json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=list(range(1,17)))))');cmd+=(--compilation-config "$cfg")
else
  cfg=$(python3 -c 'import json;print(json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=list(range(3,49,3)))))')
  cmd+=(--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2,"enforce_eager":true}' --compilation-config "$cfg")
fi
printf '%q ' "${cmd[@]}" > "$out/argv";sha256sum "$root/models/w8-canonical/quant_model_weights.safetensors.index.json" g6_compare_modes.py w8_service_cell.py > "$out/input.sha256"
id=$(sudo -n docker run -d --pull=never --restart=no --name "$name" --network host --shm-size 8g --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$root/models/w8-canonical:/model:ro" -e STRATA_G6_INITIALIZE_INSPECTOR="${STRATA_G6_INITIALIZE_INSPECTOR:?}" -e ASCEND_RT_VISIBLE_DEVICES=0 -e HCCL_BUFFSIZE=512 -e OMP_NUM_THREADS=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True "$img" "${cmd[@]}")
echo "$id" > "$out/container.txt"
cleanup(){ sudo -n docker logs "$id" > "$out/server.log" 2>&1 || :;sudo -n docker stop -t 30 "$id" >/dev/null || :;sudo -n docker inspect "$id" > "$out/container.json";npu-smi info > "$out/after";};trap cleanup EXIT
if [[ ${STRATA_G6_PROFILE_HOST:-0} == 1 ]];then sudo -n python3 watch_v030_startup_memory.py "$out" > "$out/startup-monitor.log" 2>&1 & fi
for ((i=0;i<240;i++));do if curl -fsS --max-time 2 http://127.0.0.1:18082/health >/dev/null 2>&1;then break;fi;test "$(sudo -n docker inspect -f '{{.State.Running}}' "$id")" = true;sleep 4;done
curl -fsS --max-time 3 http://127.0.0.1:18082/health; npu-smi info > "$out/ready";python3 g6_compare_modes.py "$root/project/round2/formal-inputs-242" "$out" "$mode"
