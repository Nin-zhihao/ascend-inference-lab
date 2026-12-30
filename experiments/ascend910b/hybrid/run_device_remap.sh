#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-hybrid-20261207
out=$(mktemp -d remap-25.XXXXXX)
printf '%s\n' "$out"
trap 'npu-smi info > "$out/after"' EXIT
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
sha256sum device_remap_probe.py single-layer-freeze.json freeze_inputs.py slots.py fused_sigmoid_gating_recurrent_decode_optimized_patched.py > "$out/manifest"
image=quay.nju.edu.cn/ascend/sglang@sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5
printf '%s\n' "$image" > "$out/image"
sudo -n docker run --rm --pull=never --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -e OMP_NUM_THREADS=1 -v "$PWD:/probe:ro" -v "$PWD/$out:/evidence" --entrypoint bash "$image" -lc 'python3 -u /probe/device_remap_probe.py /evidence' > "$out/probe.log" 2>&1
