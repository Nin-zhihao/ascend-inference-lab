#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
if ! bash run_k_prefill_diagnosis.sh;then echo 'CPU prefill diagnostic incomplete; see k-prefill-diagnosis evidence.' >&2;fi
q=service-qualification.WXjO1w; [[ -f g2-series.mvC6Tw/ring-retry.exit && $(cat g2-series.mvC6Tw/ring-retry.exit) == 0 ]] || exit 0;test ! -e "$q/ring-smoke.started" || exit 0
python3 - <<'PY'
import json
from pathlib import Path
r=[json.loads(i) for i in Path('eager-ring.41Yvuo/ring.jsonl').read_text().splitlines()];assert len(r)==10 and all(j['speedup']>1 and j['max_abs']==0 for j in r)
PY
exec 7>"$q/ring-smoke.lock";flock -n 7 || exit 1;date -Ins > "$q/ring-smoke.started"
env W8_MODE=eager STRATA_P_EXEC=ring STRATA_P_SLOT_COUNT=128 P_CHECK_BATCH=1 bash run_p_device.sh w8 statefix p-graph-build.T9dSBp > "$q/ring-smoke.log" 2>&1
run=$(basename "$(tail -1 "$q/ring-smoke.log")");python3 - "$run" > "$q/ring-smoke-result.json" <<'PY'
import json,re,sys
from pathlib import Path
r=Path(sys.argv[1]);log=(r/'server.log').read_text();assert len(set(re.findall(r'STRATA_STORE layer=(\d+) slots=128 bytes=810024960 backend=acl_ring_async',log)))==40 and re.search(r'STRATA_FORWARD .*backend=acl_ring_async',log);ref=Path('b0-eager-w8-statefix.vxbUdO');ids=lambda x:json.loads(x.read_bytes())['output_ids'];assert ids(r/'response.json')==ids(ref/'response.json');b=json.loads((r/'batch-summary.json').read_text());assert [x['c'] for x in b]==[1,4,8,16] and all(x['c']==x['exact']==x['success'] for x in b);print(json.dumps(dict(run=str(r),whole_model_layers=40,backend='acl_ring_async',single_long_request_tokens=32,batches=b),indent=2))
PY
