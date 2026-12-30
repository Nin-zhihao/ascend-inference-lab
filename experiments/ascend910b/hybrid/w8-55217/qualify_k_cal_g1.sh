#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 9>"$q/k-cal-g1.lock";flock -n 9 || exit 1
[[ ! -e $q/k-cal-g1.started ]] || exit 0
tag=k-native-swiglu;if [[ -s $q/k-native-swiglu-health.started ]];then tag=k-native-swiglu-health;fi;k=$(cat "$q/$tag.started");test -s "$k/exit";if [[ $(cat "$k/exit") != 0 ]];then exit 0;fi
ref=g1-base.RV1mIk;out=$(mktemp -d k-cal-g1.XXXXXX);echo "$out" > "$q/k-cal-g1.started";trap 'echo "$?" > "$out/exit"' EXIT
if W8_G1_IMPL=cpu-cal G1_LIMIT=300 bash run_g1_service.sh candidate "$ref" > "$out/launch.log" 2>&1;then rc=0;else rc=$?;fi
run=$(basename "$(tail -1 "$out/launch.log")");[[ $run =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ ]];echo "$run" > "$out/run";test "$rc" = 0
python3 - "$run" "$ref" <<'PY'
import json,sys,re
from pathlib import Path
r,b=map(Path,sys.argv[1:]);cfg=json.loads((r/'container.json').read_bytes())[0];base=json.loads((b/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:4e9dce26595b90e8b4538863619401599fab5aa71e720a9104ac7353fd56b632' and cfg['HostConfig']['Memory']==cfg['HostConfig']['MemorySwap']==48*2**30 and cfg['Config']['Cmd']==base['Config']['Cmd'];assert {'STRATA_W8_CPU_SLOTS=128','STRATA_K_NATIVE_SWIGLU=1','STRATA_K_WEIGHT_FIRST=1','STRATA_K_ROUTER_INPUT=1'}<=set(cfg['Config']['Env']);assert (r/'g1-source.sha256').read_bytes()==(b/'g1-source.sha256').read_bytes();assert [(m['Source'],m['RW']) for m in cfg['Mounts'] if m['Destination']=='/model']==[(m['Source'],False) for m in base['Mounts'] if m['Destination']=='/model'];assert ('No running processes found in NPU 0' in (r/'npu-after.txt').read_text());log=(r/'server.log').read_text();assert len(set(re.findall(r'STRATA_K_STORE layer=(\d+) slots=128 cpu=vnni',log)))==40 and re.search(r'STRATA_K_FORWARD .*cold_routes=[1-9]',log)
PY
python3 verify_g1.py g1-frozen.json "$ref" "$run" > "$out/paired-verification.json"
