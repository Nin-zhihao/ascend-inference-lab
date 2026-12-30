#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
cand=${1:?candidate}; pid=${2:?calibration pid};[[ $cand =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ && $pid =~ ^[0-9]+$ ]]
exec 4>"$cand/quick-screen.lock";flock -n 4 || exit 1
python3 - "$pid" "$cand" <<'PY'
import os,select,sys
from pathlib import Path
pid=int(sys.argv[1]);fd=os.pidfd_open(pid);cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert cmd[1:3]==[b'continue_service_cost.sh',sys.argv[2].encode()],cmd
p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
PY
s=$(cat "$cand/next-services.started");[[ $s =~ ^service-qualification\.[a-zA-Z0-9]{6}$ ]];grep -qx 'g2 0' "$s/outcomes";g=$(tail -1 "$s/g2.log");[[ $g =~ ^g2-series\.[a-zA-Z0-9]{6}$ ]];python3 - "$g" <<'PY'
import sys,json
from pathlib import Path
assert json.loads((Path(sys.argv[1])/'result.json').read_text())['all_three_meet_threshold']
PY
test ! -e "$s/quick.started";date -Ins > "$s/quick.started";runs=()
for arm in base candidate;do
    bash run_eager_screen.sh "$arm" "$cand" > "$s/screen-$arm.log" 2>&1
    run=$(basename "$(tail -1 "$s/screen-$arm.log")");[[ $run =~ ^screen-$arm\.[a-zA-Z0-9]{6}$ ]];runs+=("$run")
done
python3 eager_screen_report.py "${runs[0]}" "${runs[1]}" > "$s/screen-result.json"
