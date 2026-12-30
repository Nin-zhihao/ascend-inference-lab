#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
container=qwen4-graph-mtp-aisbench
mkdir -p servers
exec 9> serial.lock
flock 9
printf 'timestamp\tmode\tlength\tconcurrency\tround\tstatus\n' > concurrent-status.tsv
record() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$mode" "$length" "$concurrency" "$round" "$1" >> concurrent-status.tsv
}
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
  LIMIT_SECONDS=$limit bash run_cell.sh "$mode" "$length" "$concurrency" "$tag" "$count" 0 && \
    python3 verify_cell.py "runs/$mode/$length/c$concurrency/$tag" "$length" "$count"
}
for round in 1 2 3; do
  case $round in 1) order=(C A B);; 2) order=(A B C);; 3) order=(B C A);; esac
  # A context cap shared by all modes in each tier keeps the MRV2 pinned
  # request-state allocation near the size already validated at 128K x 1.
  for tier in short medium long xlong; do
    case $tier in
      short) cap=10240; seqs=8; cells=(1024:4 1024:8 8192:4 8192:8);;
      medium) cap=18432; seqs=4; cells=(16384:4);;
      long) cap=34816; seqs=2; cells=(32768:2);;
      xlong) cap=67584; seqs=2; cells=(65536:2);;
    esac
    for mode in "${order[@]}"; do
      length=$tier
      concurrency=0
      if [[ $round != 1 && -f servers/$mode-$tier.startup_failed ]]; then
        record skipped_startup_failure
        continue
      fi
      log=servers/$mode-$tier-r$round.log
      sudo -n docker restart -t 25 "$container" >/dev/null
      sudo -n docker exec -d -e MAX_LEN="$cap" -e MAX_SEQS="$seqs" "$container" \
        bash -c "bash /evidence/serve.sh $mode > /evidence/$log 2>&1"
      if ! ready "$log"; then
        touch "servers/$mode-$tier.startup_failed"
        record startup_failed
        continue
      fi
      if ! python3 smoke.py > "servers/$mode-$tier-r$round-smoke.log" 2>&1; then record chat_probe_failed; fi
      for cell in "${cells[@]}"; do
        IFS=: read -r length concurrency <<< "$cell"
        case $concurrency in 2) n=12;; 4) n=16;; 8) n=24;; esac
        warm=$concurrency
        if [[ $length -le 16384 && $warm -lt 4 ]]; then warm=4; fi
        record warming
        if ! run "r$round-warm" "$warm" 1800; then record preflight_failed; continue; fi
        record measuring
        if run "r$round" "$n" 3600; then record measured; else record failed; fi
      done
    done
  done
done
