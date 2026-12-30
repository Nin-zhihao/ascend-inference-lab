#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=${1:?reuse qualification directory};[[ $q == reuse-qualification.* && -f $q/g2.sh ]];ref=g1-candidate.3hVkQW
# Caller owns the same fd 9 board reservation for each arm across all three pairs.
flock -n 9
mkdir "$q/memory";base=();candidate=();first='';i=0
for role in graph-base graph-gather graph-gather graph-base graph-base graph-gather;do
 W8_SERVICE_SCOPE=graph-g2 bash "$q/g2.sh" "$role" "$ref" > "$q/memory/$i.log" 2>&1
 r=$(basename "$(tail -1 "$q/memory/$i.log")");[[ $r == graph-g2-$role.* ]];echo "$role $r" >> "$q/memory/order"
 if [[ -z $first ]];then first=$r;else for f in g2-output-ids.json ordered-steps.jsonl modes.jsonl;do cmp "$first/$f" "$r/$f";done;fi
 if [[ $role == graph-base ]];then base+=("$r");else candidate+=("$r");fi;i=$((i+1))
done
python3 verify_graph_g2.py "${base[0]}" "${candidate[0]}" "${base[1]}" "${candidate[1]}" "${base[2]}" "${candidate[2]}" > "$q/memory/result.json"
