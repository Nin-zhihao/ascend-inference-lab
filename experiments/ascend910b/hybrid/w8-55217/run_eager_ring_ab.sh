#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d eager-ring.XXXXXX);echo "$out";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
b=p-graph-build.T9dSBp; img=$(cat "$b/image.id"); [[ $(cat "$b/source") == 9d67e7b12bf9e58a39a214cd9e4bf0a8a649d784 && $(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$img") == "$(cat "$b/source")" ]];echo "$img" > "$out/image.id";sha256sum eager_ring_ab.py "$b/ring.patch" route-fixtures-base.aybRML/fixtures.json > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'cd /tmp; python3 /probe/eager_ring_ab.py /probe/route-fixtures-base.aybRML /probe/costs.rPn7yt/plan /results/ring.jsonl' > "$out/stdout" 2> "$out/stderr"
test "$(wc -l < "$out/ring.jsonl")" = 10;npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
