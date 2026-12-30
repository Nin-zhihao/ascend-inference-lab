#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d contract-scope.XXXXXX);out=$(realpath "$out");echo "$out";trap 'echo $? > "$out/exit"' EXIT
p=$PWD/p-graph-build.GW3xe9/context;h=$PWD/h-w8-build.Z5mZgb/context;probe=$PWD/b0-eager-w8-statefix.vxbUdO/experts-228.jsonl
export PYTHONDONTWRITEBYTECODE=1
cp test_w8_lifetimes.py test_w8_contract.py test_eager_slots_w8.py "$out";cd "$out";sha256sum "$p"/python/sglang/kernels/ops/moe/{acl_mapped_rows,eager_slots_w8}.py "$p"/python/sglang/srt/hardware_backend/npu/moe/{w8_stage_ring,w8_contract}.py "$h"/python/sglang/kernels/ops/moe/eager_slots_w8.py test*.py > sources.sha256
python3 test_w8_lifetimes.py "$p" -v > lifetimes.log 2>&1
export PYTHONPATH="$p/python/sglang/kernels/ops/moe:$p/python/sglang/srt/hardware_backend/npu/moe";python3 test_w8_contract.py "$probe" -v > contract.log 2>&1
python3 -m unittest -v test_eager_slots_w8.SlotsTest.test_overflow_repeats_and_eviction test_eager_slots_w8.SlotsTest.test_partial_and_async_failures > paging-leases.log 2>&1
export PYTHONPATH="$h/python/sglang/kernels/ops/moe";python3 test_eager_slots_w8.py -v > hybrid-fixed-leases.log 2>&1
