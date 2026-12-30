#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for ((i=0;i<120;i++)); do
  if curl -fsS -m 2 http://127.0.0.1:18440/health >/dev/null 2>&1; then break; fi
  if grep -q 'Engine core initialization failed\|vllm serve: error' serve-tp1.log; then exit 2; fi
  sleep 5
done
curl -fsS -m 3 http://127.0.0.1:18440/health >/dev/null
python3 smoke.py
curl -fsS -m 10 http://127.0.0.1:18440/metrics > metrics-before.txt
(while true; do date -Iseconds; sudo -n npu-smi info; sleep 5; done) > npu-benchmark.log 2>&1 &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
sudo -n docker exec qwen4-a2-validation-20261210 bash /evidence/benchmark.sh
curl -fsS -m 10 http://127.0.0.1:18440/metrics > metrics-after.txt
