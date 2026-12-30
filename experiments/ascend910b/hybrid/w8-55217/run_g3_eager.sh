#!/usr/bin/env bash
# Launch formal fixed eager P only after screen + correction and memory gates support it.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
cand=${1:?verified candidate}; qual=${2:?screen result directory};[[ $cand =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ && $qual =~ ^service-qualification\.[a-zA-Z0-9]{6}$ ]]
exec 4>"$qual/g3-formal.lock";flock -n 4 || exit 1;test ! -e "$qual/g3-started"
python3 - "$cand" "$qual" <<'PY'
import json,sys
from pathlib import Path
c,q=map(Path,sys.argv[1:]);assert json.loads((c/'paired-verification.json').read_text())['passed'];g=Path((q/'g2.log').read_text().splitlines()[-1]);assert json.loads((g/'result.json').read_text())['all_three_meet_threshold'];s=json.loads((q/'screen-result.json').read_text());v=[r for r in s['cells'] if r['input'] in (8192,16384) and r['output']==1024 and r['concurrency'] in (8,16)];assert len(v)==4 and any(r['ratio']['committed_tok_s']>1 for r in v),'No measured primary benefit for this eager arm: do not claim throughput or start expensive qualification.'
PY
out=$(mktemp -d g3-eager.XXXXXX);echo "$out" >"$qual/g3-started";touch "$out/order";for arm in base candidate candidate base base candidate;do idx=$(wc -l <"$out/order");file="$out/run-$idx.log";W8_SERVICE_SCOPE=formal bash run_eager_screen.sh "$arm" "$cand" > "$file" 2>&1;run=$(basename "$(tail -1 "$file")");[[ $run =~ ^formal-$arm\.[a-zA-Z0-9]{6}$ ]];echo "$arm $run" >>"$out/order";done
python3 audit_g3_service.py "$out/order" >"$out/result.json";echo "$out"
