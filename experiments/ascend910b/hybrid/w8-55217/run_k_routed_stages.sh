#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
exec 8>"$q/k-routed-stages.lock";flock -n 8 || exit 1
[[ ! -e $q/k-routed-stages.started ]] || exit 0
previous=$(cat "$q/k-router-service.started");test -s "$previous/math.json"
b=k-w8-build.FOmoOR;img=$(cat "$b/image.id");test "$img" = sha256:89c5b65d01e638cc271362f0d93d081af75ffd9320d1a2b01a44f8b33b6112d5
out=$(mktemp -d k-routed-stages.XXXXXX);echo "$out" > "$q/k-routed-stages.started";trap 'echo "$?" > "$out/exit"' EXIT
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum k_routed_stages.py k_router_quant_table.py staged_w8.py causal-cold-routes.json k-prefill-base.Gkm0el/fixture-sha.json "$b/routed-quant.patch" > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD:/probe:ro" -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro -v "$PWD/$out:/results" -e STRATA_K_ROUTER_INPUT=1 --entrypoint bash "$img" -lc 'cd /tmp;python3 /probe/k_routed_stages.py /probe/k-prefill-base.Gkm0el /results/layers.jsonl' > "$out/stdout" 2> "$out/stderr"
test "$(wc -l < "$out/layers.jsonl")" = 5;npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
