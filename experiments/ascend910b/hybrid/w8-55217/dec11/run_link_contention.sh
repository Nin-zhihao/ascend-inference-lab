#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d link-contention.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
img=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
sha256sum w8_link_contention.py paged_experts_npu.py > "$out/sources.sha256";echo "$img" > "$out/image.id"
sudo -n docker run --rm --name "strata-$out" --pull=never --network none --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -e ASCEND_RT_VISIBLE_DEVICES=0 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/w8_link_contention.py:/probe/w8_link_contention.py:ro" -v "$PWD/paged_experts_npu.py:/probe/paged_experts_npu.py:ro" -v "$PWD/g2-ordered-candidate.zDpHJ6/store:/frozen-store:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'python3 /probe/w8_link_contention.py /frozen-store /results/result.json' > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after"
