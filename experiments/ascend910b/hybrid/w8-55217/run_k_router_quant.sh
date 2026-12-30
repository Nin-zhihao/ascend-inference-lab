#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
exec 8>"$q/k-router-quant.lock";flock -n 8 || exit 1
[[ ! -e $q/k-router-quant.started ]] || exit 0
k=$(cat "$q/k-prefill-diagnosis.started");test "$(cat "$k/exit")" = 0
fixtures=$(cat "$k/fixtures");[[ $fixtures =~ ^k-prefill-base\.[A-Za-z0-9]{6}$ ]]
out=$(mktemp -d k-router-quant.XXXXXX);echo "$out" > "$q/k-router-quant.started";trap 'echo "$?" > "$out/exit"' EXIT
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
img=$(cat k-w8-build.ePVlZf/image.id); [[ $img == sha256:71cf843da8f8b238c67a47fd1ba8500e522f4e8246992785f5e66e11ce8997da ]];echo "$img" > "$out/replay-image.id"
sha256sum k_router_quant_table.py staged_w8.py "$fixtures/fixture-sha.json" causal-cold-routes.json run_route_fixtures.sh > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc "cd /tmp;python3 /probe/k_router_quant_table.py /probe/$fixtures /results" > "$out/stdout" 2> "$out/stderr"
test "$(wc -l < "$out/layers.jsonl")" = 25
npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
