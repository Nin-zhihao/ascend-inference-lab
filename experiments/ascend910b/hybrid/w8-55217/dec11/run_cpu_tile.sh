#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
exec 9>service-qualification.WXjO1w/v2-board.lock; flock -w 28800 9
out=$(mktemp -d cpu-tile.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
pkg=$PWD/k-w8-build.IfxwJL/context/python/sglang/srt/hardware_backend/npu/moe/strata_cpu
sha256sum "$pkg/w8_kernel.cc" "$pkg/w8_store.py" bench_tile.py w8_tiled.cc > "$out/sources.sha256"
sudo -n docker run --rm --name "strata-$out" --pull=never --network none --memory 48g --memory-swap 48g -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -v "$pkg:/pkg:ro" -v "$PWD/bench_tile.py:/probe.py:ro" -v "$PWD/w8_tiled.cc:/tile.cc:ro" -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro --entrypoint bash "$(cat k-w8-build.IfxwJL/image.id)" -lc 'set -e;g++ -O3 -std=c++17 -fno-tree-vectorize -Wall -Wextra -Werror -shared -fPIC /pkg/w8_kernel.cc /tile.cc -o /tmp/paired.so;python3 /probe.py' > "$out/result.json" 2> "$out/stderr"
