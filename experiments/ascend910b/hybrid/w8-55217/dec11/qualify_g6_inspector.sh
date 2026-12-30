#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d g6-inspect-pair.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
b=g6-inspect-build.06Le0g;test "$(cat "$b/exit")" = 0;stock=sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b;img=$(cat "$b/image.id");test "$(sudo -n docker image inspect -f '{{index .Config.Labels "org.strata.g6-inspector-patch"}}' "$img")" = "$(sha256sum "$b/inspect.patch"|cut -d' ' -f1)";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
for mode in stock initialized;do
 image=$stock;enabled=0;if [[ $mode == initialized ]];then image=$img;enabled=1;fi
 sudo -n docker run --rm --pull=never --name "strata-$out-$mode" --network none --memory 48g --memory-swap 48g --shm-size 8g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/dcmi:/usr/local/dcmi:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$PWD/g6_registry_test.py:/probe.py:ro" -e ASCEND_RT_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=1 -e STRATA_G6_INITIALIZE_INSPECTOR="$enabled" "$image" python3 /probe.py > "$out/$mode.log" 2>&1
 grep '^G6_INSPECTOR ' "$out/$mode.log" | cut -d' ' -f2- > "$out/$mode.json"
done
# Reattempt end-to-end service only if model inspection passes. Prefer unmodified stock when it works.
selected=$(python3 - "$out" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);print(next((name for name in ('stock','initialized') if json.loads((p/f'{name}.json').read_bytes())['ok']),'none'))
PY
);echo "$selected" > "$out/selected";if [[ $selected == none ]];then npu-smi info > "$out/after";exit 0;fi
if [[ $selected == initialized ]];then export STRATA_G6_LOCAL_IMG="$img" STRATA_G6_INITIALIZE_INSPECTOR=1;else export STRATA_G6_LOCAL_IMG="$stock" STRATA_G6_INITIALIZE_INSPECTOR=0;fi
for mode in eager graph-only graph-mtp;do
 set +e;bash run_v030_inspected.sh "$mode" > "$out/$mode-service.log" 2>&1; rc=$?;set -e
 r=$(head -1 "$out/$mode-service.log");[[ $r =~ ^g6-v030-inspected-(eager|graph-only|graph-mtp)\.[A-Za-z0-9]{6}$ ]];echo "$mode $r $rc" >> "$out/service-order";if [[ $mode == eager && ! -s $r/ready ]];then break;fi
done
npu-smi info > "$out/after"
