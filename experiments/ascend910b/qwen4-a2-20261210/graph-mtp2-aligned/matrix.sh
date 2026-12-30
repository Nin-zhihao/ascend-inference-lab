#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c=qwen4-mtp2-aligned
export SERVER_LOG="$PWD/servers/C-unified.log"
cleanup() { sudo -n docker stop -t 25 "$c" > stop.txt; sleep 5; sudo -n npu-smi info > npu-after.txt; }
trap cleanup EXIT
ready() {
  for ((i=0;i<150;i++)); do
    if curl -fsS -m2 http://127.0.0.1:18440/health >/dev/null 2>&1; then return; fi
    if grep -Eq 'Engine core initialization failed|vllm: error|vllm serve: error' "$SERVER_LOG"; then return 1; fi
    sleep 4
  done
  return 1
}
start() {
  export SERVER_LOG="$PWD/servers/C-$1-$2.log"
  sudo -n docker restart -t 20 "$c" >/dev/null
  sudo -n docker exec -d -e MAX_LEN="$1" -e MAX_SEQS="$2" "$c" bash -c "bash /evidence/serve.sh > /evidence/servers/C-$1-$2.log 2>&1"
  ready
}
run() {
  local size=$1 concurrency=$2 tag=$3 count=$4
  LIMIT_SECONDS=2400 bash run_cell.sh C "$size" "$concurrency" "$tag" "$count" 0 && python3 verify_cell.py "runs/C/$size/c$concurrency/$tag" "$size" "$count"
}
for ((i=0;i<180;i++)); do
  if [[ -s datasets/manifest.json ]]; then break; fi
  sleep 2
done
[[ -s datasets/manifest.json ]]
unified=0
if ready && run 32768 16 preflight 16; then unified=1; fi
printf 'input_tokens\tconcurrency\tstatus\tserver_log\n' > status.tsv
for size in 1024 2048 4096 8192 16384 32768; do
  available=16
  if [[ $unified == 0 ]]; then
    for available in 16 8 4 2 1 0; do
      if [[ $available == 0 ]] || start "$((size+2048))" "$available"; then break; fi
    done
  fi
  for concurrency in 1 2 4 8 16; do
    echo "$(date -Is) $size $concurrency"
    result=failed
    if (( concurrency > available )); then result=startup_failed
    elif WARM_DATASET=1 run "$size" "$concurrency" warm 1 && run "$size" "$concurrency" r1 "$((5*concurrency))"; then result=measured
    fi
    printf '%s\t%s\t%s\t%s\n' "$size" "$concurrency" "$result" "${SERVER_LOG##*/}" >> status.tsv
  done
done
cleanup
trap - EXIT
"$HOME/workspace/.venv/bin/python" summarize.py runs summary.csv
python3 audit_runtime.py .
python3 make_report.py
files=(runs servers datasets *.sh *.py *.log *.txt *.tsv *.csv *.json report.md)
tar -czf evidence.tar.gz "${files[@]}"
sha256sum evidence.tar.gz > evidence.sha256
