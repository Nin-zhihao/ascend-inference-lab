#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
cand=${1:?candidate}; pid=${2:?service-series pid};[[ $cand =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ && $pid =~ ^[0-9]+$ ]]
exec 6>"$cand/cost-calibration.lock";flock -n 6 || exit 1
python3 - "$pid" "$cand" <<'PY'
import os,select,sys
from pathlib import Path
pid=int(sys.argv[1]);fd=os.pidfd_open(pid);cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert cmd[1:3]==[b'continue_service_gates.sh',sys.argv[2].encode()],cmd
p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
PY
s=$(cat "$cand/next-services.started");[[ $s =~ ^service-qualification\.[a-zA-Z0-9]{6}$ ]];grep -qx 'h-eager 0' "$s/outcomes"; costs=$(tail -1 "$cand/cost-run.log"); fixtures=$(basename "$(tail -1 "$cand/fixtures-run.log")"); [[ $costs =~ ^costs\.[a-zA-Z0-9]{6}$ && $fixtures =~ ^route-fixtures-base\.[a-zA-Z0-9]{6}$ ]]; test -s "$costs/after"
bash run_service_cost.sh "$cand" "$fixtures" "$costs/plan" > "$s/calibration.log" 2>&1
run=$(tail -1 "$s/calibration.log");[[ $run =~ ^service-cost\.[a-zA-Z0-9]{6}$ ]];python3 evaluate_service_cost.py "$costs/plan" "$run/measurements" "$run/frozen" > "$run/heldout-summary.txt"
