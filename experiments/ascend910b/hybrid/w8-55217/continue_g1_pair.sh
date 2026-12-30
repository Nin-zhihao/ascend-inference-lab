#!/usr/bin/env bash
# Continue this specific paired run only when the B0 reference is complete and verified.
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
ref=${1:?baseline run}; [[ $ref =~ ^g1-base\.[a-zA-Z0-9]{6}$ ]]; cid=$(cat "$ref/container.txt"); [[ $cid =~ ^[0-9a-f]{64}$ ]]
exec 9>"$ref/pair.lock"; flock -n 9 || exit 1
test "$(sudo -n docker inspect --format '{{.Name}}' "$cid")" = "/strata-hybrid-$ref";test "$(sudo -n docker inspect --format '{{.Image}}' "$cid")" = sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
sudo -n docker wait "$cid" > "$ref/b0-exit-status"; test -s "$ref/g1-result.json";test ! -e "$ref/paired-candidate.started"
python3 verify_g1.py g1-frozen.json "$ref" > "$ref/reference-verification.json"
# run_g1_service also checks port, free RAM, image source and idle NPU.
date -Ins > "$ref/paired-candidate.started"
bash run_g1_service.sh candidate "$ref" > "$ref/paired-run.log" 2>&1
