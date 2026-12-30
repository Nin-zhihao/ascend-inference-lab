#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock
flock -n 9 || exit 1
out=$(mktemp -d qualification-dec11.XXXXXX)
trap 'echo "$?" > "$out/exit"' EXIT
if W8_SERVICE_SCOPE=concurrency-ladder bash run_eager_screen.sh cpu-cal g1-candidate.3hVkQW > "$out/cpu.log" 2>&1;then echo 0 > "$out/cpu.exit";else echo "$?" > "$out/cpu.exit";fi
ref=g1-base.UpbHmk
W8_G1_IMPL=graph-gather bash run_g1_service.sh candidate "$ref" > "$out/gather.log" 2>&1
run=$(basename "$(tail -1 "$out/gather.log")")
[[ $run =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ ]]
cmp "$ref/tp_worker.py" "$run/tp_worker.py"
cmp "$ref/g1-source.sha256" "$run/g1-source.sha256"
python3 - "$run" "$ref" <<'PY'
import json,sys
from pathlib import Path
run,ref=map(Path,sys.argv[1:])
assert (run/'g1-graph-probe.sha256').read_text().split()[::2]==(ref/'g1-graph-probe.sha256').read_text().split()[::2]
container=json.loads((run/'container.json').read_bytes())[0]
assert container['Image']==Path('p-graph-build.GW3xe9/image.id').read_text().strip() and 'STRATA_W8_GATHER_WAVE=1' in container['Config']['Env']
files=list((run/'g1').glob('*/dispatch.jsonl'));assert len(files)==300
for file in files:
    rows=list(map(json.loads,file.read_text().splitlines()));assert [r['step'] for r in rows]==list(range(32)) and not rows[0]['replayed'] and all(r['replayed'] and r['mode']=='DECODE' for r in rows[1:])
PY
python3 verify_g1.py g1-frozen.json "$ref" "$run" > "$out/gather-verification.json"
