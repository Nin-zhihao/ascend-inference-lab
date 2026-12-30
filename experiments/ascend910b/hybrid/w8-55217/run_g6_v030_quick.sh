#!/usr/bin/env bash
# Isolated immutable 0.30 reference; same 48 GiB no-swap quota, localhost only.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
mode=${1:?eager or graph-mtp}; case $mode in eager|graph-mtp);;*)exit 2;;esac
if [[ $mode == eager && -s same-c8.IxojgZ/recovered-base.json && ! -s service-qualification.WXjO1w/quick-c8-repair.started ]];then
    if ! bash run_same_c8.sh resume-audit;then echo 'Repaired C8 comparison incomplete; continue independent reference.' >&2;fi
fi
if [[ $mode == graph-mtp && -s service-qualification.WXjO1w/g6-eager.exit ]];then
    if ! bash qualify_g5_eager.sh;then echo 'Eager reliability run failed; see retained evidence.' >&2;fi
fi
out=$(mktemp -d "g6-v030-$mode.XXXXXX");echo "$out";name="strata-$out"
img=sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b
root=/home/labuser/workspace/strata-910b-migration-20261203
test "$(sudo -n docker image inspect --format '{{.Id}}' "$img")" = "$img";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"; if ss -Hlt 'sport = :18082'|grep -q .;then exit 2;fi
cmd=(vllm serve /model --host 127.0.0.1 --port 18082 --served-model-name /model --tensor-parallel-size 1 --quantization ascend --max-model-len 65536 --max-num-seqs 16 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 --no-enable-prefix-caching --cudagraph-metrics --seed 42)
if [[ $mode == eager ]];then cmd+=(--enforce-eager);else
  cfg=$(python3 -c 'import json;print(json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=list(range(3,49,3)))))')
  cmd+=(--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2,"enforce_eager":true}' --compilation-config "$cfg")
fi
printf '%q ' "${cmd[@]}" > "$out/argv";sha256sum "$root/models/w8-canonical/quant_model_weights.safetensors.index.json" g6_quick_client.py w8_service_cell.py > "$out/input.sha256"
id=$(sudo -n docker run -d --pull=never --restart=no --name "$name" --network host --shm-size 8g --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$root/models/w8-canonical:/model:ro" -e ASCEND_RT_VISIBLE_DEVICES=0 -e HCCL_BUFFSIZE=512 -e OMP_NUM_THREADS=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True "$img" "${cmd[@]}")
echo "$id" > "$out/container.txt"
cleanup(){ sudo -n docker logs "$id" > "$out/server.log" 2>&1 || :;sudo -n docker stop -t 30 "$id" >/dev/null || :;sudo -n docker inspect "$id" > "$out/container.json";npu-smi info > "$out/after";};trap cleanup EXIT
for ((i=0;i<240;i++));do if curl -fsS --max-time 2 http://127.0.0.1:18082/health >/dev/null 2>&1;then break;fi;test "$(sudo -n docker inspect -f '{{.State.Running}}' "$id")" = true;sleep 4;done
curl -fsS --max-time 3 http://127.0.0.1:18082/health; npu-smi info > "$out/ready";python3 g6_quick_client.py "$root/project/round2/formal-inputs-242" "$out" "$mode"
