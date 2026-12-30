#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 9>"$q/k-swiglu-lut.lock";flock -n 9 || exit 1
[[ ! -e $q/k-swiglu-lut.started ]] || exit 0
previous=$(cat "$q/k-weight-first.started");test -s "$previous/prefix.json";if [[ $(cat "$previous/exit") == 0 ]];then exit 0;fi
b=k-w8-build.imdVLG;img=$(cat "$b/image.id");test "$img" = sha256:e285b06eb8a9df07655c668c1cd5e35de33811c78a22fd169281503bc7ee5261
out=$(mktemp -d k-swiglu-lut.XXXXXX);echo "$out" > "$q/k-swiglu-lut.started";trap 'echo "$?" > "$out/exit"' EXIT
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum k_swiglu_lut.py k_router_quant_table.py staged_w8.py causal-cold-routes.json k-prefill-base.Gkm0el/fixture-sha.json > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD:/probe:ro" -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD/$out:/results" -e STRATA_K_WEIGHT_FIRST=1 --entrypoint bash "$img" -lc 'cd /tmp;python3 /probe/k_swiglu_lut.py /probe/k-prefill-base.Gkm0el /results' > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
