#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 9>"$q/registered-service-profile.lock";flock -n 9 || exit 1
[[ ! -e $q/registered-service-profile.started ]] || exit 0
series=$(cat "$q/quick-c8-repair.started");python3 - "$series/summary.json" <<'PY'
import json,sys
r={v['role']:v for v in json.load(open(sys.argv[1]))['arms']};assert all(k in r for k in ('mapped-eager','bulk-eager'))
PY
out=$(mktemp -d registered-service-profile.XXXXXX);echo "$out" > "$q/registered-service-profile.started";trap 'echo "$?" > "$out/exit"' EXIT
for role in mapped-eager bulk-eager;do
    W8_SERVICE_SCOPE=profile-wave bash run_eager_screen.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");[[ $run =~ ^profile-wave-$role\.[a-zA-Z0-9]{6}$ ]];echo "$role $run" >> "$out/order";test -s "$run/trace-summary.json"
done
