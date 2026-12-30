#!/usr/bin/env bash
# Real H engine, same eager mode and CPU runtime as the image; no model downloads.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
candidate=${1:?verified G1 store}; fixtures=${2:?fresh route fixture}; plan=${3:?frozen cost plan directory};build=h-w8-build.SvwqQx
[[ $candidate =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ && $fixtures =~ ^route-fixtures-base\.[a-zA-Z0-9]{6}$ && $plan =~ ^costs\.[a-zA-Z0-9]{6}/plan$ ]]
python3 - "$candidate" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);assert json.loads((r/'paired-verification.json').read_text())['passed'] and json.loads((r/'identity-audit.json').read_text())['image']==Path('p-eager-build.HEwt1n/image.id').read_text().strip()
PY
image=$(cat "$build/image.id");source=$(cat "$build/source");test "$image" = sha256:bacc30e6372de0d7d1f7593648a34ba1fbdc1effafce26e4a78e961d64aaa910;test "$source" = 4f5c4c989650746f74f43ca05969447c1e2ab8cd;test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$image")" = "$source"
out=$(mktemp -d service-cost.XXXXXX); npu-smi info > "$out/before"; python3 check_npu_idle.py "$out/before"; sha256sum "$plan/ranks.json" "$plan/schedule.json" "$build/image.id" "$build/source" service_cost_replay.py > "$out/input.sha256"
sudo -n docker run --rm --pull=never --memory 48g --memory-swap 48g --ulimit memlock=-1:-1 --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -e STRATA_H_SOURCE="$source" -e STRATA_H_IMAGE="$image" -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD/$candidate/store:/frozen-store:ro" -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$image" -lc 'cd /tmp; python3 /probe/service_cost_replay.py "/probe/$1" "/probe/$2" /results/measurements' bash "$fixtures" "$plan" > "$out/stdout" 2> "$out/stderr"
npu-smi info > "$out/after"; echo "$out"
