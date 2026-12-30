#!/bin/bash
set -euo pipefail
model=$HOME/.cache/modelscope/models/Eco-Tech--Qwen4-35B-A3B-w4a8/snapshots/master
evidence=$HOME/qwen4-a2-validation-20261210
image=quay.io/ascend/vllm-ascend@sha256:bd18973e7c9131dc6ce75437fb41178314becddecdcb71f313190c12d325ddd1
sudo -n docker run -d --pull=never --name qwen4-a2-validation-20261210 --network host --shm-size=8g --ulimit memlock=-1:-1 \
  --device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$model:/model:ro" -v "$evidence:/evidence" -e ASCEND_VISIBLE_DEVICES=0 -e ASCEND_RT_VISIBLE_DEVICES=0 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 "$image" sleep infinity
sudo -n docker exec -d qwen4-a2-validation-20261210 bash -c 'bash /evidence/serve.sh > /evidence/serve-tp1.log 2>&1'
