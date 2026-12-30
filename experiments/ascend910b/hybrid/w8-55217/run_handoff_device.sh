#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d handoff-device.XXXXXX);echo "$out";npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before"
b=p-graph-build.Pm1EBE; img=$(cat "$b/image.id"); [[ $(cat "$b/source") == 5711b23ed5d25bf6a26f42727622235627466417 && $(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$img") == "$(cat "$b/source")" ]];echo "$img" > "$out/image.id";sha256sum handoff_device_probe.py "$b/publish-prefill.patch" route-fixtures-base.aybRML/fixtures.json > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc 'cd /tmp; python3 /probe/handoff_device_probe.py /probe/route-fixtures-base.aybRML /results/handoff.jsonl' > "$out/stdout" 2> "$out/stderr"
test "$(wc -l < "$out/handoff.jsonl")" = 10;npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
