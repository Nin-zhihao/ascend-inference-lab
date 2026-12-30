#!/usr/bin/env bash
# C8 memory qualification for the exact eager candidate that completed text+image G1.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
paired=${1:?verified candidate directory}; [[ $paired =~ ^g1-candidate\.[A-Za-z0-9]{6}$ ]];python3 - "$paired" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1]);verify=json.loads((r/'paired-verification.json').read_text());identity=json.loads((r/'identity-audit.json').read_text());assert verify['passed'] and verify['reference_steps']==9600 and verify['paired'] and identity['image']==Path('p-eager-build.HEwt1n/image.id').read_text().strip()
PY
exec 8>"$paired/g2-series.lock";flock -n 8 || exit 1; series=$(mktemp -d g2-series.XXXXXX);base=();candidate=()
# Independently gate host-to-graph prefill metadata before competing for service time.
if [[ ${W8_G2_REPAIR:-0} != 1 ]];then
if bash run_handoff_device.sh > "$series/handoff.log" 2>&1;then echo 0 > "$series/handoff.exit";else echo "$?" > "$series/handoff.exit";fi
if bash run_eager_ring_ab.sh > "$series/ring.log" 2>&1;then echo 0 > "$series/ring.exit";else echo "$?" > "$series/ring.exit";fi
fi
for pair in AB BA AB; do
 for ((j=0;j<2;j++));do
    case ${pair:j:1} in A) role=base;; B) role=candidate;;esac
    n=$(( ${#base[@]}+${#candidate[@]} )); logfile="$series/launch-$n.log";bash run_g2_service.sh "$role" "$paired" > "$logfile" 2>&1
    run=$(basename "$(tail -1 "$logfile")");[[ $run =~ ^g2-$role\.[A-Za-z0-9]{6}$ ]];test -s "$run/g2-window.json";test -s "$run/pool-storage.json";test -s "$run/npu-after.txt"
    if [[ $role == base ]];then base+=("$run");else candidate+=("$run");fi
    echo "$role $run" >>"$series/order.txt"
 done
done
python3 verify_g2.py "${base[0]}" "${candidate[0]}" "${base[1]}" "${candidate[1]}" "${base[2]}" "${candidate[2]}" >"$series/result.json"
# Independent B0 references. Preserve G2 results even if MTP is unsupported or differs.
for mode in eager graph;do
    if bash run_mtp_reference.sh "$mode" > "$series/mtp2-$mode.log" 2>&1;then echo 0 > "$series/mtp2-$mode.exit";else echo "$?" > "$series/mtp2-$mode.exit";break;fi
done
echo "$series"
