#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-hybrid-20261207
out=$(mktemp -d matrix.XXXXXX)
echo "$out"
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
image=quay.nju.edu.cn/ascend/sglang@sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5
sha256sum layer_matrix.py single-layer-freeze.json freeze_inputs.py paged_w4_probe.py slots.py > "$out/manifest"
extra=()
threads_list=(4 8)
splits=(tune screen)
profile_mount=()
if [[ ${1:-} == --paged-only ]]; then
 extra=(--paged-only)
 threads_list=(4)
else
 sha256sum layer0-bf16.safetensors >> "$out/manifest"
fi
if [[ ${1:-} == --profile ]]; then
 mkdir "$out/traces"
 profile_mount=(-v "$PWD/$out/traces:/traces")
 extra=(--profile-dir /traces)
 threads_list=(4)
 splits=(screen)
fi
for split in "${splits[@]}"; do
 for threads in "${threads_list[@]}"; do
 sudo -n docker run --rm --pull=never "${profile_mount[@]}" --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -e KT_EXTERNAL_NPU_REPORT_SUBSCRIBER=1 -e OMP_NUM_THREADS=1 -v /home/labuser/workspace/strata-910b-migration-20261203/models/w4-canonical:/model:ro -v "$PWD:/probe:ro" --entrypoint bash "$image" -lc 'set -eu; cd /probe; echo "d8ac5b3ae42dcef23c7db918a441304f05a3d1ed2a904717566135231a3d06bb  kt-avx2-cp311.tar.xz" | sha256sum -c -; mkdir /tmp/kt; tar xf kt-avx2-cp311.tar.xz -C /tmp/kt; cd /tmp; PYTHONPATH=/tmp/kt:${PYTHONPATH:-} python3 -u /probe/layer_matrix.py "$@"' bash "$split" "$threads" "${extra[@]}" > "$out/$split-$threads.log" 2>&1
 done
done
npu-smi info > "$out/after"
