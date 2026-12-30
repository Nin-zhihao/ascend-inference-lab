#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
out=$(mktemp -d graph-primary-chunk16k.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
python3 - <<'PY'
import json
from pathlib import Path
q=Path('qualification-dec11.feYQS2');assert (q/'exit').read_text().strip()=='0' and json.loads((q/'gather-verification.json').read_bytes())['passed']
PY
for role in graph-base graph-gather;do
    W8_SERVICE_SCOPE=primary-screen bash run_graph_primary_chunk16k.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");[[ $run == primary-screen-$role.* ]];echo "$role $run" >> "$out/order"
done
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
q=Path(sys.argv[1]);runs={k:Path(v) for k,v in (l.split() for l in (q/'order').read_text().splitlines())};assert set(runs)=={'graph-base','graph-gather'};rows=[]
for length in (8192,16384):
 for c in (8,16):
    values={}
    for role,r in runs.items():
        s=json.loads((r/f'cells/{length}-1024-c{c}/summary.json').read_bytes());assert s['ok']==s['attempted']==max(30,5*c) and s['full_concurrency_seen'] and s['observed']['graph_steps']==s['observed']['steps']>0;values[role]=s
    base,can=values['graph-base'],values['graph-gather'];rows.append(dict(length=length,c=c,cells=values,ratio=can['committed_tok_s']/base['committed_tok_s'],latency_ratio={k:can['p95'][k]/base['p95'][k] for k in base['p95']}))
(q/'screen.json').write_text(json.dumps(dict(rows=rows,formal=False,measured_primary_gain=any(r['ratio']>1 for r in rows)),indent=2))
PY
