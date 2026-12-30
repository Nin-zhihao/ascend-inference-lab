#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock -w 28800 9
out=$(mktemp -d g6-soc-check.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";img=sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b
for mode in plain torch-init;do
 sudo -n docker run --rm --pull=never --name "strata-$out-$mode" --network none --memory 48g --memory-swap 48g --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$PWD/check_v030_import.py:/probe.py:ro" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 "$img" python3 /probe.py "$mode" > "$out/$mode.log" 2>&1
 grep '^G6_IMPORT ' "$out/$mode.log" | cut -c11- > "$out/$mode.json"
done
npu-smi info > "$out/after"
