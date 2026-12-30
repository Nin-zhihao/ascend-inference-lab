#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d reuse-prefill-layers.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
b=p-reuse-prefill.kinN9F;test "$(cat "$b/exit")" = 0;img=$(cat "$b/image.id");test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$img")" = "$(cat "$b/source")";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
sudo -n docker run --rm --pull=never --name "strata-$out" --network none --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -e STRATA_W8_GATHER_WAVE=1 -e STRATA_W8_REUSE_PREFILL=1 -e STRATA_W8_PUBLISH_PREFILL=1 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/g2-ordered-candidate.zDpHJ6/store:/store:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'python3 /probe/reuse_prefill_layer.py' > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after"
