#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d reuse-screen.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
python3 - <<'PY'
import os,select
from pathlib import Path
q=Path('reuse-g1-driver.swY2Dx');pid=int((q/'pid').read_text())
try:fd=os.pidfd_open(pid)
except ProcessLookupError:pass
else:
 if Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:2]==[b'bash',b'qualify_reuse_g1.sh']:
    poll=select.poll();poll.register(fd,select.POLLIN);poll.poll()
 os.close(fd)
PY
g=reuse-g1-follow.GNbCCy;test "$(cat "$g/exit")" = 0;python3 -c 'import json,sys;assert json.load(open(sys.argv[1]))["passed"]' "$g/verification.json"
python3 make_reuse_screen.py run_gather_pair_service.sh "$out/runner.sh";bash -n "$out/runner.sh";sha256sum "$out/runner.sh" w8_service_cell.py > "$out/source.sha256"
# Parent runner resolves check_npu_idle and resource samplers relative to its file.
for probe in check_npu_idle.py watch_host_cpu.py watch_p_memory.py;do ln -s "$(realpath "$probe")" "$out/$probe";done
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
touch "$out/order"
for arm in 0 1 1 0;do
 i=$(wc -l < "$out/order" 2>/dev/null || echo 0); log="$out/cell-$i.log"
 W8_SERVICE_SCOPE=same-c8 STRATA_COMPARE_REUSE="$arm" bash "$out/runner.sh" graph-gather g1-candidate.3hVkQW > "$log" 2>&1
 r=$(basename "$(tail -1 "$log")");[[ $r =~ ^same-c8-graph-gather\.[A-Za-z0-9]{6}$ ]];echo "$arm $r" >> "$out/order"
done
python3 audit_reuse_screen.py "$out" > "$out/result.json"
