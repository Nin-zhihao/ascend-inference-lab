#!/usr/bin/env bash
# Keep the qualification reservation serial; do not make an unrelated microbenchmark
# failure block G2 or an independent candidate's smoke. Each arm has an idle check.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
cand=${1:?G1 candidate}; pid=${2:?cost workflow pid}; [[ $cand =~ ^g1-candidate\.[A-Za-z0-9]{6}$ && $pid =~ ^[0-9]+$ ]]
exec 7>"$cand/next-services.lock"; flock -n 7 || exit 1
python3 - "$pid" "$cand" <<'PY'
import os,select,sys
from pathlib import Path
pid=int(sys.argv[1]);fd=os.pidfd_open(pid);args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert args[1:3]==[b'continue_cost_runs.sh',sys.argv[2].encode()],args
p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
PY
python3 - "$cand" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1]);v=json.loads((p/'paired-verification.json').read_text());assert v['passed'] and v['paired'] and v['reference_steps']==9600
PY
test ! -e "$cand/next-services.started";out=$(mktemp -d service-qualification.XXXXXX); echo "$out" > "$cand/next-services.started"
run() {
    local label=$1 rc; shift
    npu-smi info > "$out/$label.before";python3 check_npu_idle.py "$out/$label.before" || exit 1
    if "$@" >"$out/$label.log" 2>&1;then rc=0;else rc=$?;fi
    echo "$label $rc" >> "$out/outcomes"; return "$rc"
}
run g2 bash run_g2_series.sh "$cand" || :
# A device-graph smoke must first pass noncaptured execution of the same image.
if run mapped-eager env W8_MODE=eager P_CHECK_BATCH=1 bash run_p_device.sh w8 statefix p-graph-build.8wVHIz;then
    run mapped-graph env W8_MODE=graph P_CHECK_BATCH=1 bash run_p_device.sh w8 statefix p-graph-build.8wVHIz || :
fi
run k-eager env P_CHECK_BATCH=1 bash run_k_service.sh w8 statefix k-w8-build.ppVDtT || :
# Fixed diagnostic placement matches K. Do not fit policy or report heldout speed using it.
placement_sha=$(sha256sum causal-cold-routes.json |cut -d' ' -f1)
run h-eager env STRATA_H_PLACEMENT="$PWD/causal-cold-routes.json" STRATA_H_PLACEMENT_SHA256="$placement_sha" STRATA_H_POLICY=H STRATA_H_RETURN=H1 P_CHECK_BATCH=1 bash run_h_service.sh w8 statefix h-w8-build.SvwqQx || :
npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after";cat "$out/outcomes"
awk '$2!=0{bad=1} END{exit bad}' "$out/outcomes"
