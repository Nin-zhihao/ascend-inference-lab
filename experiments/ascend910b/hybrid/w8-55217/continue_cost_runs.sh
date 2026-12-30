#!/usr/bin/env bash
# One lab reservation: verify the previous G1 and H-return run, then capture disjoint fixtures.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
cand=${1:?candidate run}; [[ $cand =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ ]]; pid=${2:?identified current qualification process}; [[ $pid =~ ^[0-9]+$ ]]
exec 5>"$cand/cost-workflow.lock"; flock -n 5 || exit 1
python3 - "$pid" "$cand" <<'PY'
import os,select,sys
from pathlib import Path
pid=int(sys.argv[1]);fd=os.pidfd_open(pid);cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert cmd[1:4]==[b'continue_after_g1.sh',b'g1-base.RV1mIk',sys.argv[2].encode()],cmd
poll=select.poll();poll.register(fd,select.POLLIN);poll.poll();os.close(fd)
PY
python3 - "$cand" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);assert json.loads((p/'paired-verification.json').read_text())['passed'];r=Path((p/'returns-run.log').read_text().splitlines()[-1]);assert r.parent==Path('.') and r.name.startswith('returns.') and (r/'after').exists()
for c in [8,16]:
 d=json.loads((r/f'c{c}.json').read_text());assert set(d['cases'])=={'H1','H2','H3'} and all(len(v['samples_us'])==100 for v in d['cases'].values())
PY
test ! -e "$cand/cost-workflow.started"; date -Ins > "$cand/cost-workflow.started"
bash run_route_fixtures.sh base > "$cand/fixtures-run.log" 2>&1
run=$(basename "$(tail -1 "$cand/fixtures-run.log")");[[ $run =~ ^route-fixtures-base\.[a-zA-Z0-9]{6}$ ]]; test -s "$run/fixtures.json"
python3 replay_placement_w8.py "$run" "$run/placement.json" --fresh-fixture
bash run_cost_fixtures.sh "$run" > "$cand/cost-run.log" 2>&1
