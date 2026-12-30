#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d returns.XXXXXX)
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
sudo -n docker run --rm --pull=never --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802 -lc 'set -eu; cd /tmp; for c in 8 16; do python3 /probe/hybrid_returns_w8.py "$c" /results/c$c.json; done' >"$out/stdout" 2>"$out/stderr"
npu-smi info > "$out/after"
# This wrapper owns the reservation until it returns. A separate experimental
# kernel must not invalidate successfully measured H1/H2/H3 or overwrite their files.
if bash run_fused_gather.sh > "$out/fused-run.log" 2>&1;then echo 0 > "$out/fused-exit";else echo "$?" > "$out/fused-exit";fi
echo "$out"
