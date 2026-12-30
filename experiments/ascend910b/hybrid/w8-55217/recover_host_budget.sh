#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
if bash run_eager_fault_device.sh;then :;else echo 'Eager fault validation failed; see retained evidence.' >&2;fi
if bash qualify_k_joint.sh;then :;else echo 'K native-joint did not qualify; see separate precision results.' >&2;fi
q=service-qualification.WXjO1w; [[ -s $q/outcomes ]] || exit 0;grep -qx 'mapped-eager 1' "$q/outcomes" || exit 0
[[ ! -e $q/host-budget.started ]] || exit 0;grep -q 'MemoryError: layer 39: headroom' p-device-eager-w8-statefix.cKePP9/server.log;test "$(cat g2-series.mvC6Tw/handoff.exit)" = 0
exec 7>"$q/host-budget.lock";flock -n 7 || exit 1;date -Ins > "$q/host-budget.started";out=$(mktemp -d host-budget-service.XXXXXX);echo "$out" > "$q/host-budget.run";build=p-graph-build.uS8l4a;plan=host-budget.2nejYv/plan.json;d=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f;test "$(cat "$build/source")" = 47e8875498a84498c3e3143a0b952ee4eb7010bf
for mode in eager graph;do
    if env W8_MODE="$mode" P_CHECK_BATCH=1 STRATA_W8_PUBLISH_PREFILL=1 STRATA_P_SLOT_COUNT=160 STRATA_W8_SLOT_PLAN="$plan" STRATA_W8_SLOT_PLAN_SHA256="$d" bash run_p_device.sh w8 statefix "$build" > "$out/$mode.log" 2>&1;then
        run=$(basename "$(tail -1 "$out/$mode.log")");[[ $run =~ ^p-device-$mode-w8-statefix\.[a-zA-Z0-9]{6}$ ]];python3 verify_native_budget.py "$run" "$plan" "$mode" > "$out/$mode.json";echo "$mode $run" >> "$out/order"
    else echo "$mode failed" >> "$out/order";exit 1;fi
done
