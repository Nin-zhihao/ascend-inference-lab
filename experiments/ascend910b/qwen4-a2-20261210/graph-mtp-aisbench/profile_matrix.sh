#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ $(ps -p "$(cat concurrent.pid)" -o stat= | cut -c1) =~ ^[SRDT]$ ]]; do sleep 15; done
exec 9> serial.lock
flock 9
c=qwen4-graph-mtp-aisbench
cleanup() { sudo -n docker stop -t 25 "$c" > stop.txt || true; sleep 10; sudo -n npu-smi info > npu-after.txt; }
trap cleanup EXIT
sed '/^exec vllm/i\mode_args+=(--profiler-config '\''{"profiler":"torch","torch_profiler_dir":"/evidence/profile","torch_profiler_with_stack":false,"ignore_frontend":true}'\'')' serve.sh > serve-profile.sh
bash -n serve-profile.sh
sudo -n docker restart -t 25 "$c" >/dev/null
sudo -n docker exec -d -e MAX_SEQS=1 "$c" bash -c 'bash /evidence/serve-profile.sh C > /evidence/profile-server.log 2>&1'
for ((i=0;i<240;i++)); do
  if curl -fsS -m2 http://127.0.0.1:18440/health >/dev/null 2>&1; then break; fi
  if grep -Eq 'Engine core initialization failed|vllm: error|vllm serve: error' profile-server.log; then exit 1; fi
  sleep 5
done
curl -fsS -m3 http://127.0.0.1:18440/health >/dev/null
status=0
python3 profile_requests.py || status=$?
if [[ -d profile ]]; then
  sudo -n tar -czf profile.tar.gz profile
  sudo -n chown "$(id -u):$(id -g)" profile.tar.gz
  sha256sum profile.tar.gz > profile.sha256
fi
exit "$status"
