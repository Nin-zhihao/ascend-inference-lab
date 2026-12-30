#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock;flock -w 172800 9
out=$(mktemp -d graph-g2-series.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
test "$(cat qualification-dec11.feYQS2/exit)" = 0;test "$(sha256sum host-budget.2nejYv/plan.json|cut -d' ' -f1)" = 5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f
base=();candidate=();ref=;i=0
for role in graph-base graph-gather graph-gather graph-base graph-base graph-gather;do
  W8_SERVICE_SCOPE=graph-g2 bash run_graph_g2_service.sh "$role" g1-candidate.3hVkQW > "$out/$i.log" 2>&1
  run=$(basename "$(tail -1 "$out/$i.log")"); [[ $run == graph-g2-$role.* ]];echo "$role $run" >> "$out/order"
  if [[ -z $ref ]];then ref=$run;else
    python3 ordered_first_difference.py "$ref" "$run" > "$out/contrast-$i.json"
    cmp "$ref/g2-output-ids.json" "$run/g2-output-ids.json";cmp "$ref/ordered-steps.jsonl" "$run/ordered-steps.jsonl";cmp "$ref/modes.jsonl" "$run/modes.jsonl"
  fi
  if [[ $role == graph-base ]];then base+=("$run");else candidate+=("$run");fi
  i=$((i+1))
done
python3 verify_graph_g2.py "${base[0]}" "${candidate[0]}" "${base[1]}" "${candidate[1]}" "${base[2]}" "${candidate[2]}" > "$out/result.json"
