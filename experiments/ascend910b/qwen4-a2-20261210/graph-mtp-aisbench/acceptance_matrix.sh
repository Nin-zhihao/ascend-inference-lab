#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
container=qwen4-graph-mtp-aisbench
exec 9> serial.lock
flock -n 9
printf 'timestamp\tmode\tlength\tconcurrency\tround\tstatus\n' > concurrent-status.tsv
record() { printf '%s\tC\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$length" "$level" "$round" "$1" >> concurrent-status.tsv; }
ready() {
  for ((i=0;i<240;i++)); do
    if curl -fsS -m2 http://127.0.0.1:18440/health >/dev/null 2>&1; then return; fi
    if grep -Eq 'Engine core initialization failed|vllm: error|vllm serve: error' "$1"; then return 1; fi
    sleep 5
  done
  return 1
}
run() {
  local tag=$1 count=$2 limit=$3
  LIMIT_SECONDS=$limit bash run_cell.sh C "$length" "$level" "$tag" "$count" 0 && \
    python3 verify_cell.py "runs/C/$length/c$level/$tag" "$length" "$count"
}
for round in 1 2 3; do
  for tier in g4 g8 m4 m2 l2 serial; do
    case $tier in
      g4) cap=10240; seqs=4; cells=(1024:4 8192:4);;
      g8) cap=10240; seqs=8; cells=(1024:8 8192:8);;
      m4) cap=18432; seqs=4; cells=(16384:4);;
      m2) cap=34816; seqs=2; cells=(32768:2);;
      l2) cap=67584; seqs=2; cells=(65536:2);;
      serial) cap=135168; seqs=1; cells=(1024:1 8192:1 16384:1 32768:1 65536:1 131072:1);;
    esac
    if [[ $tier == serial && $round == 1 ]]; then continue; fi
    log=servers/C-$tier-r$round.log
    if [[ $tier != g4 || $round != 1 ]]; then
      sudo -n docker restart -t 25 "$container" >/dev/null
      sudo -n docker exec -d -e MAX_LEN="$cap" -e MAX_SEQS="$seqs" "$container" \
        bash -c "bash /evidence/serve.sh > /evidence/$log 2>&1"
    fi
    if ! ready "$log"; then
      for cell in "${cells[@]}"; do IFS=: read -r length level <<< "$cell"; record startup_failed; done
      continue
    fi
    if ! python3 smoke.py > "servers/C-$tier-r$round-smoke.log" 2>&1; then
      for cell in "${cells[@]}"; do IFS=: read -r length level <<< "$cell"; record preflight_failed; done
      continue
    fi
    for cell in "${cells[@]}"; do
      IFS=: read -r length level <<< "$cell"
      case $level in 1) n=8;; 2) n=12;; 4) n=16;; 8) n=24;; esac
      warm=$level
      if [[ $length -le 16384 && $warm -lt 4 ]]; then warm=4; fi
      record warming
      if ! run "r$round-warm" "$warm" 1800; then record preflight_failed; continue; fi
      record measuring
      if run "r$round" "$n" 3600; then record measured; else record failed; fi
    done
  done
done
