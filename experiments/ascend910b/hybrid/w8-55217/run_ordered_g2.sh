#!/usr/bin/env bash
# Diagnose output instability without weakening the original comparison.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;c=g1-candidate.3hVkQW
test -s g2-series.Llo3My/order.txt && test "$(wc -l < g2-series.Llo3My/order.txt)" = 6 || exit 0
grep -q 'AssertionError: output_digest' "$q/g2-repair.log" || grep -q 'AssertionError: output_digest' "$q/g2.log" || exit 0
test ! -e "$q/ordered.started" || exit 0;exec 4>"$q/ordered.lock";flock -n 4 || exit 1
out=$(mktemp -d g2-series.XXXXXX);echo "$out" > "$q/ordered.started";base=();candidate=();i=0
for role in base base candidate candidate base base candidate;do
    bash run_g2_ordered_service.sh "$role" "$c" > "$out/$i.log" 2>&1
    run=$(basename "$(tail -1 "$out/$i.log")");[[ $run =~ ^g2-ordered-$role\.[A-Za-z0-9]{6}$ ]];echo "$role $run" >> "$out/order.txt"
    if ((i==0));then reference=$run;else
        python3 ordered_first_difference.py "$reference" "$run" > "$out/contrast-$i.json"
        cmp "$reference/g2-output-ids.json" "$run/g2-output-ids.json" || { echo "divergent $role $run" > "$out/reject";exit 1; }
        if [[ $role == base ]];then base+=("$run");else candidate+=("$run");fi
    fi
    i=$((i+1))
done
python3 verify_g2.py "${base[0]}" "${candidate[0]}" "${base[1]}" "${candidate[1]}" "${base[2]}" "${candidate[2]}" > "$out/result.json"
python3 - "$out/result.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['all_three_meet_threshold']
PY
# Preserve the failed comparison, make the new prerequisite discoverable by
# qualification and the independent eager screen. No historical run is relabelled.
echo "$out" >> "$q/g2.log";echo 'ordered-g2 0' >> "$q/outcomes";echo 'g2 0' >> "$q/outcomes"
for mode in eager graph;do
    if bash run_mtp_reference.sh "$mode" > "$out/mtp2-$mode.log" 2>&1;then echo 0 > "$out/mtp2-$mode.exit";else echo "$?" > "$out/mtp2-$mode.exit";break;fi
done
echo "$out"
