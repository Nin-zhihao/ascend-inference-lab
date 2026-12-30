#!/bin/bash
# Backfill standalone capacity for the already-running first revision of the driver.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=reuse-qualification.gmkGL8
python3 - <<'PY'
import os,select
from pathlib import Path
pid=int(Path('reuse-primary-driver.opbjPD/pid').read_text())
try:fd=os.pidfd_open(pid)
except ProcessLookupError:pass
else:
 if Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:2]==[b'bash',b'qualify_reuse_primary.sh']:
  p=select.poll();p.register(fd,select.POLLIN);p.poll()
 os.close(fd)
PY
if test -e "$q/memory";then echo 'Existing memory experiment present';exit 0;fi
python3 - <<'PY'
from pathlib import Path
import json
q=Path('reuse-g1-follow.GNbCCy');assert (q/'exit').read_text().strip()=='0' and json.loads((q/'verification.json').read_bytes())['passed']
PY
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
bash run_reuse_memory_pairs.sh "$q"
