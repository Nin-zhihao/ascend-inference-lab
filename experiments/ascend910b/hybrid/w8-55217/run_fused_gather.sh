#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d fused-gather.XXXXXX); echo "$out"; npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum fused_page_in_w8.py fused_native_ab.py fused_byte_probe.py compact_page_in.py fast_decide.py b0-eager-w8-statefix.vxbUdO/route-c{8,16}-00-00{2,3,4}.pt > "$out/inputs.sha256"
img=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802;echo "$img" > "$out/image.id"; npu=(--device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
sudo -n docker run --rm --name "strata-$out" --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g "${npu[@]}" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'set -eu; cd /tmp; python3 /probe/fused_byte_probe.py /results/bytes.json; for c in 8 16; do python3 /probe/fused_native_ab.py "$c" 128 /results/c$c.jsonl; done' > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after";python3 fused_ab_report.py "$out" > "$out/summary.json"
