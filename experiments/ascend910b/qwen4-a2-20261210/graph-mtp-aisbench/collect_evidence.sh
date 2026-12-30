#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ $(ps -p "$(cat profile.pid)" -o stat= | cut -c1) =~ ^[SRDT]$ ]]; do sleep 15; done
exec 9> serial.lock
flock 9
"$HOME/workspace/.venv/bin/python" summarize.py runs summary.csv
python3 audit_runtime.py .
python3 render_tables.py summary.csv tables.md --audit runtime-audit.json
python3 coverage.py .
python3 finalize_report.py .
shopt -s nullglob
files=(runs servers datasets summary.csv tables.md runtime-audit.json coverage.csv performance-report.md report-draft.md *.sh *.py *.txt *.tsv *.log *.pid profile-request-*.json)
if [[ -f profile.sha256 ]]; then files+=(profile.sha256); fi
tar -czf evidence.tar.gz.partial -- "${files[@]}"
mv evidence.tar.gz.partial evidence.tar.gz
sha256sum evidence.tar.gz > evidence.sha256
sha256sum -c evidence.sha256
if [[ -f profile.sha256 ]]; then sha256sum -c profile.sha256; fi
printf 'archive_verified\t%s\n' "$(date -Is)" > delivery-status.tsv
