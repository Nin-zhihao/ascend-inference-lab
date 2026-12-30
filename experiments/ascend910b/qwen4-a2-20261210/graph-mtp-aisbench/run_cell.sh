#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export MODE=${1:?mode} INPUT_LEN=${2:?input tokens} CONCURRENCY=${3:?concurrency}
repeat=${4:?repeat}; n=${5:?requests}; warmup=${6:?warmups}
export DATASET="$PWD/datasets/$INPUT_LEN.jsonl"
run="$PWD/runs/$MODE/$INPUT_LEN/c$CONCURRENCY/$repeat"
mkdir -p "$(dirname "$run")"
mkdir "$run"
sed -e "s#__MODE__#$MODE#g" -e "s#__INPUT_LEN__#$INPUT_LEN#g" -e "s#__CONCURRENCY__#$CONCURRENCY#g" -e "s#__DATASET__#$DATASET#g" run_config.py > "$run/run_config.py"
{ printf 'MODE=%s\nINPUT_LEN=%s\nCONCURRENCY=%s\nDATASET=%s\nN=%s\nW=%s\n' "$MODE" "$INPUT_LEN" "$CONCURRENCY" "$DATASET" "$n" "$warmup"; sha256sum "$DATASET"; } > "$run/manifest.txt"
server_log=$(find "$PWD/servers" -maxdepth 1 -type f -name "$MODE-*.log" ! -name '*-smoke.log' -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')
if [[ $MODE == C && -z $server_log ]]; then server_log="$PWD/preflight-C-seq1.log"; fi
server_offset=0
if [[ -n $server_log ]]; then
  server_offset=$(stat -c %s "$server_log")
  printf 'SERVER_LOG=%s\nSERVER_LOG_OFFSET=%s\n' "$server_log" "$server_offset" >> "$run/manifest.txt"
fi
url=http://127.0.0.1:18440
curl -fsS -m 15 "$url/metrics" > "$run/metrics-before.txt"
(while true; do date -Iseconds; sudo -n npu-smi info; free -m; head -1 /proc/stat; curl -fsS -m 2 "$url/metrics" | grep -E '^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|num_preemptions_total)\{' || true; sleep 5; done) > "$run/resources.txt" 2>&1 &
monitor=$!
finish() {
  status=${benchmark_exit:-$?}
  kill "$monitor" 2>/dev/null || true
  curl -fsS -m 15 "$url/metrics" > "$run/metrics-after.txt" || true
  if [[ -n $server_log ]]; then
    tail -c "+$((server_offset + 1))" "$server_log" > "$run/server-window.log" || true
  fi
  printf '%s\n' "$status" > "$run/exit-code.txt"
}
trap finish EXIT
benchmark_exit=0
stdbuf -oL -eL timeout --signal=INT --kill-after=30s "${LIMIT_SECONDS:-14400}s" \
  "$HOME/workspace/.venv/bin/ais_bench" "$run/run_config.py" --mode perf --work-dir "$run/aisbench" \
  --num-prompts "$n" --num-warmups "$warmup" --max-num-workers 1 > "$run/aisbench.log" 2>&1 || benchmark_exit=$?
if [[ $benchmark_exit == 2 ]]; then
  python3 verify_cell.py "$run" "$INPUT_LEN" "$n"
else
  exit "$benchmark_exit"
fi
