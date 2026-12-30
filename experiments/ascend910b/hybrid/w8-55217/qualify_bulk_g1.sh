#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 6>"$q/bulk-g1.lock";flock -n 6 || exit 1
[[ ! -e $q/bulk-g1.started ]] || exit 0
series=$(cat "$q/quick-c8-repair.started");test "$(cat bulk-service.tw9coV/exit)" = 0
python3 - "$series/summary.json" <<'PY'
import json,sys
r={v['role']:v for v in json.load(open(sys.argv[1]))['arms']};assert all(k in r for k in ('bulk-eager','mapped-eager'));assert r['bulk-eager']['observed']['decode_rows'].get('8',0)>0
PY
out=$(mktemp -d bulk-g1.XXXXXX);echo "$out" > "$q/bulk-g1.started";trap 'echo "$?" > "$out/exit"' EXIT
ref=g1-base.RV1mIk
if W8_G1_IMPL=bulk G1_LIMIT=300 bash run_g1_service.sh candidate "$ref" > "$out/service.log" 2>&1;then rc=0;else rc=$?;fi
r=$(basename "$(tail -1 "$out/service.log")");[[ $r =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ ]];echo "$r" > "$out/run";test "$rc" = 0
python3 - "$r" "$ref" <<'PY'
import json,re,sys
from pathlib import Path
r,b=map(Path,sys.argv[1:]);cfg=json.loads((r/'container.json').read_bytes())[0];base=json.loads((b/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:c0e3fb4bc383af48ac4b264016e0f97423b33d71b9accd9d8586f5b4bf4fb8a5' and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and cfg['Config']['Cmd']==base['Config']['Cmd'];assert {'STRATA_W8_REGISTERED_WAVE=1','STRATA_W8_DEVICE_PAGER=1','STRATA_W8_PAGED_SLOTS=160'}<=set(cfg['Config']['Env']);assert (r/'g1-source.sha256').read_bytes()==(b/'g1-source.sha256').read_bytes();assert [(m['Source'],m['RW']) for m in cfg['Mounts'] if m['Destination']=='/model']==[(m['Source'],False) for m in base['Mounts'] if m['Destination']=='/model'];assert ('No running processes found in NPU 0' in (r/'npu-after.txt').read_text());store=re.findall(r'STRATA_STORE layer=(\d+) slots=(\d+) bytes=\d+ backend=(acl_mapped_device|native_full)',(r/'server.log').read_text());plan=json.loads(Path('host-budget.2nejYv/plan.json').read_bytes())['slots'];assert sorted((int(l),int(k),b) for l,k,b in store)==[(i,k,'native_full' if k==256 else 'acl_mapped_device') for i,k in enumerate(plan)]
PY
python3 verify_g1.py g1-frozen.json "$ref" "$r" > "$out/paired-verification.json"
