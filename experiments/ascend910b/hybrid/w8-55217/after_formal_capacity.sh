#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 6>"$q/g4-capacity.lock";flock -n 6 || exit 1
python3 - <<'PY'
import os,select
from pathlib import Path
p=1335685;fd=os.pidfd_open(p);assert Path(f'/proc/{p}/cmdline').read_bytes().split(b'\0')[1:3]==[b'after_quick_g3.py',b'1298983'];s=select.poll();s.register(fd,select.POLLIN);s.poll();os.close(fd)
PY
[[ -s $q/formal-admission.json && ! -e $q/g4-capacity.started ]];out=$(mktemp -d g4-capacity.XXXXXX);echo "$out" > "$q/g4-capacity.started";trap 'echo "$?" > "$out/exit"' EXIT
for i in 1 2 3;do W8_SERVICE_SCOPE=capacity-anchor bash run_eager_screen.sh base g1-candidate.3hVkQW > "$out/base-anchor-$i.log" 2>&1;r=$(basename "$(tail -1 "$out/base-anchor-$i.log")");[[ $r =~ ^capacity-anchor-base\.[a-zA-Z0-9]{6}$ ]];echo "$r" >> "$out/anchors";done
python3 audit_g4_capacity.py "$out" anchor > "$out/envelope.json";sha256sum "$out/envelope.json" > "$out/envelope.sha256"
for role in base candidate;do sha256sum -c "$out/envelope.sha256";W8_SERVICE_SCOPE=capacity-scan bash run_eager_screen.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1;r=$(basename "$(tail -1 "$out/$role.log")");[[ $r =~ ^capacity-scan-$role\.[a-zA-Z0-9]{6}$ ]];echo "$role $r" >> "$out/scan-order";done
python3 audit_g4_capacity.py "$out" scan > "$out/result.json"
