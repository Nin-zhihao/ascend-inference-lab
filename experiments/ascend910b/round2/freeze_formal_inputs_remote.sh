#!/usr/bin/env bash
set -euo pipefail
cd /home/armuser/strata-910b-poc-20261116/round2
for i in $(seq 1 600); do
    if test -s screen-242/production-restored.json; then break; fi
    sleep 5
done
python3 -c 'import json; d=json.load(open("screen-242/production-restored.json")); assert d["passed"] and d["health"] == 200'
root=/experiment/round2
pinned=sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db
test "$(sudo -n docker image inspect -f '{{.Id}}' "$pinned")" = "$pinned"
sudo -n docker run --rm --network none --volumes-from strata-910b-e0-20261116 \
    --user "$(id -u):$(id -g)" --cpus 0.75 --env OMP_NUM_THREADS=1 --env TOKENIZERS_PARALLELISM=false \
    --env HF_HUB_OFFLINE=1 --entrypoint /usr/local/python3.12.16/bin/python3.12 \
    "$pinned" "$root/routing-242-src/freeze_formal_inputs.py" /models/35b "$root/formal-inputs-242" \
    /experiment/evidence/e4-screen-inputs/manifest.json /experiment/evidence/g1-frozen.json

