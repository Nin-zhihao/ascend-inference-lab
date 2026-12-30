#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
run=${1:?completed fixture run}; [[ $run =~ ^route-fixtures-base\.[a-zA-Z0-9]{6}$ ]]; test -f "$run/npu-after.txt"
out=$(mktemp -d costs.XXXXXX); npu-smi info >"$out/before"; python3 check_npu_idle.py "$out/before"
OPENBLAS_NUM_THREADS=1 python3 replay_crosslayer_w8.py "$run" "$out/crosslayer-heldout.json" --fresh
python3 choose_cost_fixtures.py "$run" "$out/plan"
sha256sum "$out/plan/schedule.json" "$out/plan/ranks.json" matched_ph_w8.py measure_cost_fixtures.py > "$out/input.sha256"
sudo -n docker run --rm --pull=never --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802 -lc 'cd /tmp; python3 /probe/measure_cost_fixtures.py "/probe/$1" /results/plan /results' bash "$run" >"$out/stdout" 2>"$out/stderr"
npu-smi info >"$out/after";echo "$out"
