#!/usr/bin/env bash
# Follow the exact screen reservation; only then run serial, independent references.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
pid=${1:?live screen pid};cand=g1-candidate.3hVkQW;q=service-qualification.WXjO1w
exec 7>"$q/g6-quick.lock";flock -n 7 || exit 1
python3 - "$pid" "$cand" <<'PY'
import os,select,sys
from pathlib import Path
pid=int(sys.argv[1]);fd=os.pidfd_open(pid);cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert cmd[1:3]==[b'continue_eager_screen.sh',sys.argv[2].encode()],cmd
p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
PY
test ! -e "$q/g6-quick.started";date -Ins > "$q/g6-quick.started"
for mode in eager graph-mtp;do
    if bash run_g6_v030_quick.sh "$mode" > "$q/g6-$mode.log" 2>&1;then echo 0 > "$q/g6-$mode.exit";else echo "$?" > "$q/g6-$mode.exit";break;fi
done
