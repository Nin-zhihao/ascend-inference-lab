#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d k-split-oracle.XXXXXX); echo "$out"; npu-smi info >"$out/before";python3 check_npu_idle.py "$out/before";img=$(cat k-w8-build.ppVDtT/image.id)
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'cd /tmp;python3 /probe/k_split_oracle.py /results/result.jsonl' >"$out/stdout" 2>"$out/stderr"
test "$(wc -l <"$out/result.jsonl")" = 10
npu-smi info > "$out/after"
