#!/usr/bin/env bash
# Advance only a fully validated, identified candidate; never restart an incomplete run.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
base=${1:?base run}; cand=${2:?candidate run};[[ $base =~ ^g1-base\.[a-zA-Z0-9]{6}$ && $cand =~ ^g1-candidate\.[a-zA-Z0-9]{6}$ ]]
id=$(cat "$cand/container.txt"); [[ $id =~ ^[0-9a-f]{64}$ ]]; test "$(sudo -n docker inspect --format '{{.Name}}' "$id")" = "/strata-hybrid-$cand"; test "$(sudo -n docker inspect --format '{{.Image}}' "$id")" = "$(cat p-eager-build.HEwt1n/image.id)"
exec 9>"$cand/qualification.lock"; flock -n 9 || exit 1
sudo -n docker wait "$id" > "$cand/final-wait-status"; test -s "$cand/g1-result.json";test ! -e "$cand/next-phase.started"
python3 g1_identity.py candidate "$cand" > "$cand/identity-audit.json"
python3 verify_g1.py g1-frozen.json "$base" "$cand" > "$cand/paired-verification.json"
# H2/H3 use read-only frozen fixtures. No second serving process is left running.
date -Ins > "$cand/next-phase.started"
bash run_hybrid_returns.sh > "$cand/returns-run.log" 2>&1
