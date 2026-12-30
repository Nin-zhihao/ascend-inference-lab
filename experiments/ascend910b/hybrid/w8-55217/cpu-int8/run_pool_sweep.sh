#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d cpusweep.XXXXXX)
sha256sum w8_dot.cc grouped.inc pool_sweep.py w8_store.py > "$out/manifest"
cat w8_dot.cc grouped.inc > "$out/w8_grouped.cc"
g++ -std=c++17 -O3 -fno-tree-vectorize -shared -fPIC -Wall -Wextra -Werror "$out/w8_grouped.cc" -o "$out/grouped.so"
sudo -n docker run --rm --pull=never --memory 48g --memory-swap 48g -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD:/probe:ro" -v "$PWD/$out:/results" -v /home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical:/model:ro --entrypoint bash sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802 -lc 'cd /tmp; python3 /probe/pool_sweep.py /results/grouped.so /model /probe/b0-eager-w8-statefix.vxbUdO/route-c8-00-003.pt /results/c8.jsonl' >"$out/stdout" 2>"$out/stderr"
echo "$out"
