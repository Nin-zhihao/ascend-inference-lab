#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
exec 8>"$q/g5-eager.lock";flock -n 8 || exit 1
[[ ! -e $q/g5-eager.started ]] || exit 0
python3 - <<'PY'
import json
from pathlib import Path
p=Path('g1-candidate.3hVkQW');assert json.loads((p/'paired-verification.json').read_bytes())['passed'] and json.loads((p/'identity-audit.json').read_bytes())['image']==Path('p-eager-build.HEwt1n/image.id').read_text().strip();assert json.loads(Path('g2-series.pKdi7x/result.json').read_bytes())['all_three_meet_threshold']
PY
out=$(mktemp -d g5-eager.XXXXXX);echo "$out" > "$q/g5-eager.started";trap 'echo "$?" > "$out/exit"' EXIT
W8_SERVICE_SCOPE=soak bash run_eager_screen.sh candidate g1-candidate.3hVkQW > "$out/launch.log" 2>&1
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^soak-candidate\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";python3 audit_w8_soak.py "$r" > "$out/result.json"
