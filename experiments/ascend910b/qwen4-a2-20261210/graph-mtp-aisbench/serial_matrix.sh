#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
c=qwen4-graph-mtp-aisbench
sizes=(1024 8192 16384 32768 65536 131072)
mkdir -p servers
exec 9> serial.lock
flock -n 9
printf 'timestamp\tmode\tlength\tround\tstatus\n' > serial-status.tsv
record() { printf '%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" "$4" >> serial-status.tsv; }
ready() {
  for ((i=0;i<240;i++)); do
    if curl -fsS -m2 http://127.0.0.1:18440/health >/dev/null 2>&1; then return; fi
    if grep -Eq 'Engine core initialization failed|vllm: error|vllm serve: error' "$1"; then return 1; fi
    sleep 5
  done
  return 1
}
run() {
  local mode=$1 length=$2 tag=$3 count=$4 deadline=$5
  LIMIT_SECONDS=$deadline bash run_cell.sh "$mode" "$length" 1 "$tag" "$count" 0 && python3 verify_cell.py "runs/$mode/$length/c1/$tag" "$length" "$count"
}
for round in 1 2 3; do
  case $round in 1) order=(C A B);; 2) order=(A B C);; 3) order=(B C A);; esac
  for mode in "${order[@]}"; do
    if [[ $round == 1 && $mode == C ]]; then
      log=preflight-C-seq1.log
    else
      log=servers/${mode}-r${round}.log
      sudo -n docker restart -t 25 "$c" >/dev/null
      sudo -n docker exec -d -e MAX_SEQS=1 "$c" bash -c "bash /evidence/serve.sh $mode > /evidence/$log 2>&1"
    fi
    if ! ready "$log"; then record "$mode" all "$round" startup_failed; continue; fi
    if ! python3 smoke.py > "servers/${mode}-r${round}-smoke.log" 2>&1; then record "$mode" all "$round" chat_probe_failed; fi
    for length in "${sizes[@]}"; do
      if [[ $length -le 16384 ]]; then warm=4; else warm=1; fi
      record "$mode" "$length" "$round" warming
      if ! run "$mode" "$length" "r${round}-warm" "$warm" 1800; then record "$mode" "$length" "$round" preflight_failed; continue; fi
      record "$mode" "$length" "$round" measuring
      if run "$mode" "$length" "r${round}" 8 3600; then record "$mode" "$length" "$round" measured; else record "$mode" "$length" "$round" failed; fi
    done
  done
done
