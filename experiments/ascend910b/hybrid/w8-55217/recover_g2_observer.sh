#!/usr/bin/env bash
# Run only under an already-exclusive smoke reservation, before it creates a service.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;c=g1-candidate.3hVkQW; prev=g2-series.mvC6Tw
[[ -s $q/outcomes ]] || exit 0;grep -qx 'g2 0' "$q/outcomes" && exit 0
grep -qx 'g2 1' "$q/outcomes" || exit 0;test ! -e "$q/g2-repair.started" || exit 0
cid=$(cat g2-base.iVSGXk/container.txt);test "$(sudo -n docker inspect --format '{{.State.Running}}' "$cid")" = false;grep -q "No module named 'w8_worker_origins'" g2-base.iVSGXk/server.log;test "$(wc -l < handoff-device.HbLAlJ/handoff.jsonl)" = 10
exec 7>"$q/g2-repair.lock";flock -n 7 || exit 1; date -Ins > "$q/g2-repair.started";cp "$q/g2.log" "$q/first-g2.log"
if W8_G2_REPAIR=1 bash run_g2_series.sh "$c" > "$q/g2-repair.log" 2>&1;then
    last=$(tail -1 "$q/g2-repair.log");[[ $last =~ ^g2-series\.[a-zA-Z0-9]{6}$ ]];test -s "$last/result.json";echo "$last" >>"$q/g2.log";echo 'g2-repair 0' >> "$q/outcomes";echo 'g2 0' >> "$q/outcomes"
else echo "g2-repair $?" >> "$q/outcomes";fi
