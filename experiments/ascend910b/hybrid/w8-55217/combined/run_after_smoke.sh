#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
state=${1:?output directory required}
wait_pid=${2:-}
if [[ -n $wait_pid ]]; then
    while ps -p "$wait_pid" -o args= | grep -Fq 'combined/run_matrix.py combined-perf-smoke --smoke'; do
        sleep 10
    done
fi
export PYTHONPATH="$PWD"
exec python3 -u combined/run_matrix.py "$state"
