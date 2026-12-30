#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/labuser/workspace/strata-910b-migration-20261203
IMAGE='quay.io/ascend/vllm-ascend@sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b'
NAME=strata-migration-smoke
sudo docker rm -f "$NAME" >/dev/null 2>&1 || true
sudo docker run --rm --name "$NAME" --device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc --network host --ipc=host --shm-size=16g \
  -e ASCEND_VISIBLE_DEVICES=0 -e SOC_VERSION=Ascend910B1 -e HCCL_CONNECT_TIMEOUT=120 -e LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver \
  -v "$ROOT:/migration" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --entrypoint bash "$IMAGE" -lc '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
python3 - <<"PY"
import torch, torch_npu
print({"torch":torch.__version__,"torch_npu":torch_npu.__version__,"device":torch.npu.get_device_name(0)})
x=torch.arange(16,device="npu",dtype=torch.float16).reshape(4,4)
print((x@x.T).cpu())
PY
python3 -m pip show vllm vllm-ascend torch-npu | sed -n "1,80p"
'

