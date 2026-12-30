#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
exec 9>"$q/eager-fault.lock"
flock -n 9 || exit 1
[[ ! -e $q/eager-fault.started ]] || exit 0
out=$(mktemp -d eager-fault.XXXXXX)
echo "$out" > "$q/eager-fault.started"
trap 'echo "$?" > "$out/exit"' EXIT
img=$(cat p-eager-build.HEwt1n/image.id)
[[ $img == sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810 ]]
npu-smi info > "$out/before"
python3 check_npu_idle.py "$out/before"
sha256sum eager_fault_device.py p-eager-build.HEwt1n/source > "$out/input.sha256"
echo "$img" > "$out/image.id"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v "$PWD:/probe:ro" --entrypoint bash "$img" -lc 'cd /tmp; python3 /probe/eager_fault_device.py' > "$out/stdout" 2> "$out/stderr"
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1])
rows=[json.loads(line) for line in (out/'stdout').read_text().splitlines() if line.startswith('{"layer"')]
assert len(rows)==8 and sum(r.get('failed_before_output',False) for r in rows)==1 and sum(r.get('exact_output',False) for r in rows)==7
(out/'audit.json').write_text(json.dumps(rows,indent=2))
PY
npu-smi info > "$out/after"
python3 check_npu_idle.py "$out/after"
