#!/bin/bash
set -euo pipefail
cd /home/armuser/strata-910b-poc-20261116/round2
r=w8-stock-modes-244/production-restored.json
end=$((SECONDS + 3000))
while ! python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["health"]==200 and d["restored"] and d["passed"]' "$r" 2>/dev/null; do
    if (( SECONDS >= end )); then echo 'Production recovery record did not arrive'; exit 1; fi
    sleep 15
done
test -s slot-freeze-242/freeze.json
test ! -e piecewise-243-driver.log
exec python3 -u piecewise-243-src/run_piecewise_probe_remote.py 243 b2b1823f3792a97af37bed841c6eb2a44e523872e0659e083f531a492af09cfd slot-freeze-242/w4-eager-candidate.json >piecewise-243-driver.log 2>&1
