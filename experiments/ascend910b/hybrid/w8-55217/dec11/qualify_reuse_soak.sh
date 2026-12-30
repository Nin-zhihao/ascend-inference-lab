#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=${1:?completed reuse qualification directory};[[ $q == reuse-qualification.* ]];test "$(cat "$q/exit")" = 0
if ! test -s "$q/matrix/result.json";then echo 'No qualified formal matrix';exit 0;fi
if ! python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["pass_g3"])' "$q/matrix/result.json";then echo 'Throughput gate failed';exit 0;fi
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
python3 make_graph_soak.py "$q/g2.sh" "$q/soak.sh" reuse;bash -n "$q/soak.sh"
W8_SERVICE_SCOPE=graph-g2 bash "$q/soak.sh" graph-gather g1-candidate.3hVkQW > "$q/g5-launch.log" 2>&1
r=$(basename "$(tail -1 "$q/g5-launch.log")");[[ $r == g5-gather-graph.* ]];python3 - "$r" "$q" <<'PY'
import json,sys
from pathlib import Path
from audit_graph_soak import audit
r,q=map(Path,sys.argv[1:]);result=audit(r,reuse=True);(q/'g5-result.json').write_text(json.dumps(result,indent=2));assert result['passed']
PY
