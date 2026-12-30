#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d calibrated-cost-pair.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
mkdir "$out/build";cp Dockerfile.cost-pair "$out/build/Dockerfile";k=$(cat k-w8-build.IfxwJL/image.id);p=$(cat p-graph-build.GW3xe9/image.id);test "$k" = sha256:4e9dce26595b90e8b4538863619401599fab5aa71e720a9104ac7353fd56b632;test "$p" = sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc
sudo -n docker build --network none --pull=false --iidfile "$PWD/$out/image.id" --build-arg CPU_IMAGE="$k" --build-arg PAGE_IMAGE="$p" "$out/build" > "$out/build.log" 2>&1
exec 9>service-qualification.WXjO1w/v2-board.lock;flock -w 172800 9
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum paired_k_p.py k-w8-build.IfxwJL/image.id p-graph-build.GW3xe9/image.id costs.rPn7yt/plan/{ranks,schedule}.json > "$out/input.sha256"
sudo -n docker run --rm --name "strata-$out" --pull=never --network none --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -e STRATA_K_ROUTER_INPUT=1 -e STRATA_K_WEIGHT_FIRST=1 -e STRATA_K_NATIVE_SWIGLU=1 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD/g2-ordered-candidate.zDpHJ6/store:/store:ro" -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$(cat "$out/image.id")" -lc 'python3 /probe/paired_k_p.py' > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after";test "$(wc -l < "$out/pairs.jsonl")" = 60
