#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-hybrid-20261207
out=$(mktemp -d copy-attribution.XXXXXX)
echo "$out"
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
sha256sum copy_attribution.py freeze_inputs.py single-layer-freeze.json paged_w4_probe.py slots.py > "$out/manifest"
image=quay.nju.edu.cn/ascend/sglang@sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5
sudo -n docker run --rm --pull=never --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -e OMP_NUM_THREADS=1 -v /home/labuser/workspace/strata-910b-migration-20261203/models/w4-canonical:/model:ro -v "$PWD:/probe:ro" --entrypoint bash "$image" -lc 'python3 -u /probe/copy_attribution.py' > "$out/probe.log" 2>&1
npu-smi info > "$out/after"
