#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock -w 172800 9
out=$(mktemp -d graph-g3-admission.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
# Primary and G2 scripts are queued before this one. Check completed artifacts,
# identical frozen image/protocol, and reject incomplete or ambiguous evidence.
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
q=Path(sys.argv[1]);pp=list(Path('.').glob('graph-primary-pair.*/screen.json'));gg=list(Path('.').glob('graph-g2-series.*/result.json'));assert len(pp)==len(gg)==1,('Missing or ambiguous completed precursor',pp,gg);p,g=pp[0],gg[0];assert all((f.parent/'exit').read_text().strip()=='0' for f in (p,g));s=json.loads(p.read_bytes());m=json.loads(g.read_bytes());good=bool(m['all_three_meet_threshold'] and s['measured_primary_gain']);(q/'decision.json').write_text(json.dumps(dict(primary=str(p),memory=str(g),full_matrix_admitted=good,scope='prequalification only; a skipped formal matrix has no G3 score'),indent=2));
PY
if ! python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["full_matrix_admitted"])' "$out/decision.json";then exit 0;fi
touch "$out/order"
for role in base candidate candidate base base candidate;do
   i=$(wc -l < "$out/order" 2>/dev/null || echo 0);arm=graph-base;if [[ $role == candidate ]];then arm=graph-gather;fi
   W8_SERVICE_SCOPE=formal bash run_graph_formal_service.sh "$arm" g1-candidate.3hVkQW > "$out/run-$i.log" 2>&1
   run=$(basename "$(tail -1 "$out/run-$i.log")");[[ $run == formal-$arm.* ]];echo "$role $run" >> "$out/order"
done
python3 audit_graph_formal.py "$out/order" > "$out/result.json"
