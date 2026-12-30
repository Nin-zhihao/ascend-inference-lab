#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=$(mktemp -d reuse-qualification.XXXXXX);echo "$q";trap 'echo $? > "$q/exit"' EXIT
python3 prepare_reuse_qualification.py "$q";for stage in primary g2 formal;do bash -n "$q/$stage.sh";done
python3 - <<'PY'
import os,select,json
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
ref=g1-candidate.3hVkQW
for role in graph-base graph-gather;do
 W8_SERVICE_SCOPE=primary-screen bash "$q/primary.sh" "$role" "$ref" > "$q/primary-$role.log" 2>&1
 r=$(basename "$(tail -1 "$q/primary-$role.log")");[[ $r == primary-screen-$role.* ]];echo "$role $r" >> "$q/order"
done
python3 - "$q" <<'PY'
import sys,json
from pathlib import Path
from audit_primary_quick import compare
q=Path(sys.argv[1]);r=compare(q,reuse=True);r['any_primary_improvement']=any(c['throughput_ratio']>1 for c in r['cells']);(q/'primary.json').write_text(json.dumps(r,indent=2))
PY
bash run_reuse_memory_pairs.sh "$q"
if ! python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["all_three_meet_threshold"])' "$q/memory/result.json";then echo 'G2 below threshold' > "$q/stop";exit 0;fi
if ! python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["any_primary_improvement"])' "$q/primary.json";then echo 'No quick primary gain' > "$q/stop";exit 0;fi
mkdir "$q/matrix";i=0
for role in base candidate candidate base base candidate;do
 arm=graph-base;if [[ $role == candidate ]];then arm=graph-gather;fi
 W8_SERVICE_SCOPE=formal bash "$q/formal.sh" "$arm" "$ref" > "$q/matrix/$i.log" 2>&1
 r=$(basename "$(tail -1 "$q/matrix/$i.log")");[[ $r == formal-$arm.* ]];echo "$role $r" >> "$q/matrix/order";i=$((i+1))
done
python3 - "$q" <<'PY'
import sys,json
from pathlib import Path
from audit_graph_formal import audit
q=Path(sys.argv[1]);(q/'matrix/result.json').write_text(json.dumps(audit(Path.cwd(),q/'matrix/order',reuse=True),indent=2))
PY
