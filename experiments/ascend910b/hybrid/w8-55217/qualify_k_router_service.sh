#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
exec 7>"$q/k-router-service.lock";flock -n 7 || exit 1
[[ ! -e $q/k-router-service.started ]] || exit 0
out=$(mktemp -d k-router-service.XXXXXX);echo "$out" > "$q/k-router-service.started";trap 'echo "$?" > "$out/exit"' EXIT
b=k-w8-build.FOmoOR;img=$(cat "$b/image.id");test "$img" = sha256:89c5b65d01e638cc271362f0d93d081af75ffd9320d1a2b01a44f8b33b6112d5;f=k-prefill-base.Gkm0el
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum "$b/routed-quant.patch" k_router_quant_table.py qualify_router_math.py "$f/fixture-sha.json" > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc "cd /tmp;python3 /probe/qualify_router_math.py /probe/$f /results/math.json" > "$out/stdout" 2> "$out/stderr"
if env P_CHECK_BATCH=1 STRATA_K_ROUTER_INPUT=1 bash run_k_service.sh w8 statefix "$b" > "$out/launch.log" 2>&1;then echo 0 > "$out/smoke.exit";else echo "$?" > "$out/smoke.exit";fi
r=$(basename "$(tail -1 "$out/launch.log")");[[ $r =~ ^k-eager-w8-statefix\.[a-zA-Z0-9]{6}$ ]];python3 audit_free_prefix.py b0-eager-w8-statefix.vxbUdO "$r" > "$out/prefix.json";echo "$r" > "$out/run"
python3 - "$r" "$out" <<'PY'
import json,sys
from pathlib import Path
r,o=map(Path,sys.argv[1:]);cfg=json.loads((r/'container.json').read_bytes())[0];assert cfg['Image']=='sha256:89c5b65d01e638cc271362f0d93d081af75ffd9320d1a2b01a44f8b33b6112d5' and 'STRATA_K_ROUTER_INPUT=1' in cfg['Config']['Env'];a=json.loads((o/'prefix.json').read_bytes());assert len(a['comparable_steps'])==33 and a['all_comparable_logits_in_tolerance'] and (o/'smoke.exit').read_text().strip()=='0'
PY
