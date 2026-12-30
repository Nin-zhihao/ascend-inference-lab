#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d graph-g3-chunk16k.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
# Primary and G2 scripts are queued before this one. Check completed artifacts,
# identical frozen image/protocol, and reject incomplete or ambiguous evidence.
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
q=Path(sys.argv[1]); pp=list(Path('.').glob('graph-primary-chunk16k.*/screen.json'));assert len(pp)==1
p=pp[0];assert (p.parent/'exit').read_text().strip()=='0'
for line in (p.parent/'order').read_text().splitlines():
 role,run=line.split();cfg=json.loads((Path(run)/'container.json').read_bytes())[0];assert '--chunked-prefill-size 16384 ' in cfg['Config']['Cmd'][-1]
from audit_primary_quick import compare
raw=compare(p.parent);(q/'primary-request-audit.json').write_text(json.dumps(raw,indent=2));s=json.loads(p.read_bytes());assert s['measured_primary_gain']==any(row['throughput_ratio']>1 for row in raw['cells'])
(q/'screen-decision.json').write_text(json.dumps(dict(primary=str(p),primary_gain=s['measured_primary_gain'])))
PY
if ! python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["primary_gain"])' "$out/screen-decision.json";then exit 0;fi
bash qualify_graph_g2_chunk16k.sh > "$out/g2.log" 2>&1
g=$(head -1 "$out/g2.log");[[ $g == graph-g2-chunk16k.* ]];test "$(cat "$g/exit")" = 0
python3 - "$g" "$out" <<'PY'
from pathlib import Path
import json,sys
g,q=map(Path,sys.argv[1:]);v=json.loads((g/'result.json').read_bytes());(q/'decision.json').write_text(json.dumps(dict(memory=str(g),full_matrix_admitted=v['all_three_meet_threshold'])))
PY
if ! python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["full_matrix_admitted"])' "$out/decision.json";then exit 0;fi
touch "$out/order"
for role in base candidate candidate base base candidate;do
   i=$(wc -l < "$out/order" 2>/dev/null || echo 0);arm=graph-base;if [[ $role == candidate ]];then arm=graph-gather;fi
   W8_SERVICE_SCOPE=formal bash run_graph_formal_chunk16k.sh "$arm" g1-candidate.3hVkQW > "$out/run-$i.log" 2>&1
   run=$(basename "$(tail -1 "$out/run-$i.log")");[[ $run == formal-$arm.* ]];echo "$role $run" >> "$out/order"
done
python3 audit_graph_formal.py "$out/order" > "$out/result.json"
