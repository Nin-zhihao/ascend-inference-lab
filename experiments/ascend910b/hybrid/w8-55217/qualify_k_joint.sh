#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;b=k-w8-build.ePVlZf;test "$(cat "$b/source")" = 03e5f6d38166882c77255130556a85db6636588d
test ! -e "$q/k-joint.started" || exit 0;exec 8>"$q/k-joint.lock";flock -n 8 || exit 1
out=$(mktemp -d k-joint-check.XXXXXX);echo "$out" > "$q/k-joint.started"
# Preserve output from an incomplete batch check too. No permission to promote
# unless the native logits check passes; no tuning on this diagnostic prompt.
if P_CHECK_BATCH=1 bash run_k_service.sh w8 statefix "$b" > "$out/launch.log" 2>&1;then echo 0 > "$out/smoke.exit";else echo "$?" > "$out/smoke.exit";fi
run=$(basename "$(tail -1 "$out/launch.log")"); [[ $run =~ ^k-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];grep -q 'STRATA_K_FORWARD combine=native_joint' "$run/server.log"
python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$run" > "$out/prefix.json";python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);d=json.loads((p/'prefix.json').read_text());print(d['prefix_match'],d['all_comparable_logits_in_tolerance']);assert d['prefix_match']==32 and len(d['comparable_steps'])==33 and d['all_comparable_logits_in_tolerance'] and (p/'smoke.exit').read_text().strip()=='0'
PY
