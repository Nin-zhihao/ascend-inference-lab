#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
exec 8>"$q/concurrency-ladder.lock";flock -n 8 || exit 1
[[ ! -e $q/concurrency-ladder.started ]] || exit 0
python3 - <<'PY'
import json
from pathlib import Path
r=json.loads(Path('same-c8-repair.Qn75XF/summary.json').read_bytes())['arms'];a={v['role']:v for v in r};assert a['ring']['tok_s']>a['candidate']['tok_s'] and all(a[k]['observed']['decode_rows']=={'8':640} for k in ('base','candidate','ring'))
PY
out=$(mktemp -d concurrency-ladder.XXXXXX);echo "$out" > "$q/concurrency-ladder.started";trap 'echo "$?" > "$out/exit"' EXIT
for role in base ring candidate;do
    W8_SERVICE_SCOPE=concurrency-ladder bash run_eager_screen.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");[[ $run =~ ^concurrency-ladder-$role\.[A-Za-z0-9]{6}$ ]];echo "$role $run" >> "$out/order"
    python3 audit_concurrency_ladder.py "$out" > "$out/report.next";mv -T "$out/report.next" "$out/report.json"
done
