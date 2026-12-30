#!/bin/bash
set -eu
cd /home/labuser/workspace/strata-w8-55217
q=$(mktemp -d reuse-traffic.XXXXXX);echo "$q";trap 'echo $? > "$q/exit"' EXIT
python3 prepare_reuse_traffic.py "$q";bash -n "$q/runner.sh"
python3 - <<'PY'
import json,os,select
from pathlib import Path
p=Path('reuse-g1-driver.swY2Dx');pid=int((p/'pid').read_text());g=Path('reuse-g1-follow.GNbCCy')
try:fd=os.pidfd_open(pid)
except ProcessLookupError:pass
else:
 if Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:2]==[b'bash',b'qualify_reuse_g1.sh']:
  poll=select.poll();poll.register(fd,select.POLLIN);poll.poll()
 os.close(fd)
assert (g/'exit').read_text().strip()=='0' and json.loads((g/'verification.json').read_bytes())['passed']
PY
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
for mode in 0 1;do
 STRATA_COMPARE_REUSE=$mode W8_SERVICE_SCOPE=graph-g2 bash "$(realpath "$q/runner.sh")" graph-gather g1-candidate.3hVkQW > "$q/$mode.log" 2>&1
 r=$(basename "$(tail -1 "$q/$mode.log")");[[ $r == traffic-graph-gather.* ]];echo "$mode $r" >> "$q/order"
done
python3 audit_reuse_traffic.py "$q" > "$q/result.json"
