#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock -w 57600 9
out=$(mktemp -d dec11-g5-sync.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
python3 - <<'PY'
from pathlib import Path
import json
assert json.loads(Path('g2-series.pKdi7x/result.json').read_bytes())['all_three_meet_threshold'];assert json.loads(Path('g1-candidate.3hVkQW/paired-verification.json').read_bytes())['passed']
PY
W8_SERVICE_SCOPE=soak bash run_eager_screen.sh candidate g1-candidate.3hVkQW > "$out/launch.log" 2>&1
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^soak-candidate\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";python3 audit_w8_soak.py "$r" > "$out/result.json"
