#!/usr/bin/env bash
# Standalone G4; candidate identity and resource evidence stay separate from G3.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock
flock 9
out=$(mktemp -d dec11-g4-capacity.XXXXXX); echo "$out";trap 'echo $? > "$out/exit"' EXIT
ref=g1-candidate.3hVkQW
python3 - <<'PY'
import json
from pathlib import Path
r=Path('g1-candidate.3hVkQW');a=json.loads((r/'identity-audit.json').read_bytes());assert a['image']==Path('p-eager-build.HEwt1n/image.id').read_text().strip();assert json.loads((r/'paired-verification.json').read_bytes())['passed'];assert json.loads(Path('g2-series.pKdi7x/result.json').read_bytes())['all_three_meet_threshold']
PY
for i in 1 2 3; do
    W8_SERVICE_SCOPE=capacity-anchor bash run_eager_screen.sh base "$ref" > "$out/base-anchor-$i.log" 2>&1
    r=$(basename "$(tail -1 "$out/base-anchor-$i.log")");[[ $r =~ ^capacity-anchor-base\.[a-zA-Z0-9]{6}$ ]]; echo "$r" >> "$out/anchors"
done
python3 audit_g4_capacity.py "$out" anchor > "$out/envelope.json";sha256sum "$out/envelope.json" > "$out/envelope.sha256"
for role in base candidate; do
    sha256sum -c "$out/envelope.sha256"
    W8_SERVICE_SCOPE=capacity-scan bash run_eager_screen.sh "$role" "$ref" > "$out/$role.log" 2>&1
    r=$(basename "$(tail -1 "$out/$role.log")");[[ $r =~ ^capacity-scan-$role\.[a-zA-Z0-9]{6}$ ]];echo "$role $r" >> "$out/scan-order"
done
python3 audit_g4_capacity.py "$out" scan > "$out/result.json"
