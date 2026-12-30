#!/usr/bin/env bash
# This reservation follows the initial mapped graph smoke. A separate candidate,
# equal expert slot total, same frozen input and output checks in both configurations.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=${1:?qualification directory};[[ $q =~ ^service-qualification\.[A-Za-z0-9]{6}$ ]]; g=$(tail -1 "$q/g2.log"); [[ $g =~ ^g2-series\.[A-Za-z0-9]{6}$ ]];test "$(cat "$g/handoff.exit")" = 0
grep -qx 'mapped-graph 0' "$q/outcomes";build=p-graph-build.r7pOLt;plan=slot-budget.92le7s/tune-plan.json;d=6e7d8ad59f265a7493629b77ba152d84e82b1b00fe56bbf9cba45c53d6d1ab59; test "$(sha256sum "$plan" |cut -d' ' -f1)" = "$d"
out=$(mktemp -d slot-qualification.XXXXXX);echo "$out";for arm in uniform adaptive;do
    envs=(STRATA_P_SLOT_COUNT=160 STRATA_W8_PUBLISH_PREFILL=1 W8_MODE=graph P_CHECK_BATCH=1)
    if [[ $arm == adaptive ]];then envs+=(STRATA_W8_SLOT_PLAN="$plan" STRATA_W8_SLOT_PLAN_SHA256="$d");fi
    env "${envs[@]}" bash run_p_device.sh w8 statefix "$build" > "$out/$arm.log" 2>&1
    run=$(basename "$(tail -1 "$out/$arm.log")");[[ $run =~ ^p-device-graph-w8-statefix\.[A-Za-z0-9]{6}$ ]];echo "$arm $run" >> "$out/order.txt"
done
python3 verify_slot_smoke.py "$out" "$plan" "$build" > "$out/result.json"
