#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
run=${1:?run directory}; [[ $run =~ ^p-eager-w8-statefix\.[A-Za-z0-9]{6}$ ]]
id=$(cat "$run/container.txt"); [[ $id =~ ^[0-9a-f]{64}$ ]]
test "$(sudo -n docker inspect --format '{{.Name}}' "$id")" = "/strata-hybrid-$run"
status=$(sudo -n docker inspect --format '{{.State.Status}}' "$id")
if [[ $status == running ]]; then
    sudo -n docker logs --tail 3 "$id" 2>&1 | cut -c1-220
    tail -1 "$run/cgroup.jsonl"; exit 0
fi
[[ -f $run/npu-after.txt ]] || { echo 'Waiting for runner cleanup'; exit 0; }
sudo -n docker inspect --format '{{json .State}}' "$id" > "$run/final-state.json"
tar czf "evidence/$run.tar.gz" --exclude="$run/store" "$run"
sha256sum "evidence/$run.tar.gz"
