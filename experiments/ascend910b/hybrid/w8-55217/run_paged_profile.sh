#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d timeline.XXXXXX)
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
sudo -n docker run --rm --pull=never --ulimit memlock=-1:-1 -e W8_PROFILE=1 -e W8_FAULT_PROBE="${W8_FAULT_PROBE:-0}" -e W8_FAST_HIT="${W8_FAST_HIT:-0}" -e W8_COMPACT="${W8_COMPACT:-0}" --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802 -lc 'set -eu; cd /tmp; for c in 8; do python3 /probe/paged_native_w8.py "$c" 128 /results/c$c.jsonl; done' >"$out/stdout" 2>"$out/stderr"
npu-smi info > "$out/after"
echo "$out"
