#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d oracle.XXXXXX)
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
g++ -std=c++17 -O3 -fno-tree-vectorize -fPIC -shared w8_dot.cc -o "$out/dot.so"
nm -D "$out/dot.so" | grep -w w8_matvec
sha256sum w8_dot.cc staged_w8.py "$out/dot.so" w8_dot_test.py b0-eager-w8-statefix.vxbUdO/route-c{1,4,8,16}-00-002.pt > "$out/manifest"
sudo -n docker run --rm --pull=never --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802 -lc 'set -eu; cd /probe; for c in 1 4 8 16; do python3 staged_w8.py /results/dot.so /model b0-eager-w8-statefix.vxbUdO/route-c$c-00-002.pt > /results/c$c.json; done' >"$out/stdout" 2>"$out/stderr"
npu-smi info > "$out/after"
echo "$out"
