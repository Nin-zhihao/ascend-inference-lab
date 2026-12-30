#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d gather-cache-controlled.XXXXXX); echo "$out"; trap 'echo $? > "$out/exit"' EXIT
cp run_gather_pair_service.sh "$out/runner.sh"
python3 make_cache_control_runner.py "$out/runner.sh";bash -n "$out/runner.sh"
for f in check_npu_idle.py watch_host_cpu.py watch_p_memory.py; do ln -s "$(realpath "$f")" "$out/$f"; done
exec 9>service-qualification.WXjO1w/v2-board.lock;flock 9
cache=$(realpath gather-graph.SVViTe/triton); test -d "$cache"; touch "$out/order"
sudo -n cp -a "$cache" "$out/seed";sudo -n python3 seal_binary_cache.py "$out/seed" > "$out/seed.json"
for role in gather-eager graph-gather graph-gather gather-eager; do
 i=$(wc -l < "$out/order"); cpdir="$PWD/$out/cache-$i";sudo -n cp -a --reflink=auto "$out/seed" "$cpdir";sudo -n python3 seal_binary_cache.py "$cpdir" | cmp - "$out/seed.json"
 W8_SERVICE_SCOPE=same-c8 W8_CACHE_COPY="$cpdir" bash "$out/runner.sh" "$role" g1-candidate.3hVkQW > "$out/run-$i.log" 2>&1
 r=$(basename "$(tail -1 "$out/run-$i.log")");[[ $r == same-c8-$role.* ]];echo "$role $r" >> "$out/order"
done
python3 audit_cache_control_pair.py "$out" > "$out/result.json"
