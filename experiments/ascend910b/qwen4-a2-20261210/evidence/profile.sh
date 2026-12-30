#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c=qwen4-a2-validation-20261210
sudo -n docker restart -t 25 "$c" >/dev/null
sudo -n docker exec -d "$c" bash -c 'bash /evidence/serve-profile.sh > /evidence/serve-profile.log 2>&1'
for ((i=0;i<80;i++)); do
  if curl -fsS -m 2 http://127.0.0.1:18440/health >/dev/null 2>&1; then break; fi
  if grep -q 'Engine core initialization failed\|vllm serve: error' serve-profile.log; then exit 2; fi
  sleep 5
done
curl -fsS -m 3 http://127.0.0.1:18440/health >/dev/null
python3 profile-request.py
