#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d router-avx2-layers.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
b=h-router-avx2.mxJH6o;test "$(cat "$b/exit")" = 0;img=$(cat "$b/image.id");test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$img")" = "$(cat "$b/source")";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
sudo -n docker run --rm --pull=never --name "strata-$out" --network none --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -e STRATA_K_AVX2_INPUT_QUANT=1 -e STRATA_K_ROUTER_INPUT=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_NATIVE_SWIGLU=1 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/g2-ordered-candidate.zDpHJ6/store:/frozen-store:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'python3 /probe/router_avx2_layers.py' > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after"
