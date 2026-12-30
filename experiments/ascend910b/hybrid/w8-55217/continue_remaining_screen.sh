#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
pid=${1:?G6 reservation PID}
exec 4>"$q/remaining-screen.lock";flock -n 4 || exit 1
python3 - "$pid" <<'PY'
import os,select,sys
from pathlib import Path
pid=int(sys.argv[1]);fd=os.pidfd_open(pid);assert Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[1:3]==[b'continue_g6_quick.sh',b'776826'];p=select.poll();p.register(fd,select.POLLIN);p.poll();os.close(fd)
PY
[[ -s $q/screen-rotation.json && ! -e $q/remaining-screen.started ]];out=$(mktemp -d remaining-screen.XXXXXX);echo "$out" > "$q/remaining-screen.started";trap 'echo "$?" > "$out/exit"' EXIT
for role in base candidate;do
    W8_RESUME_BASE=screen-base.FwEkGB bash run_eager_screen.sh "$role" g1-candidate.3hVkQW > "$out/$role.log" 2>&1
    run=$(basename "$(tail -1 "$out/$role.log")");[[ $run =~ ^screen-$role\.[A-Za-z0-9]{6}$ ]];echo "$role $run" >> "$out/order"
done
mapfile -t roots < <(cut -d' ' -f2 "$out/order");python3 eager_screen_report.py "${roots[0]}" "${roots[1]}" > "$out/report.json";cp "$out/report.json" "$q/screen-result.json"
