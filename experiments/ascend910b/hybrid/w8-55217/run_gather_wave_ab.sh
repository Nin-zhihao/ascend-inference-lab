#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w;exec 6>"$q/gather-wave.lock";flock -n 6 || exit 1
[[ ! -e $q/gather-wave.started ]] || exit 0
b=p-graph-build.GW3xe9;img=$(cat "$b/image.id");test "$img" = sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc;test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$img")" = 8785ff9fd0650e4e821dda56db777be8a9d3d48d
out=$(mktemp -d gather-wave.XXXXXX);echo "$out" > "$q/gather-wave.started";trap 'echo "$?" > "$out/exit"' EXIT
f=k-prefill-base.Gkm0el;npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum "$f/prefill-l10.pt" "$b/gather-wave.patch" gather_wave_ab.py handoff_device_probe.py > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v "$PWD:/probe:ro" -v "$PWD/$out:/results" -e W8_COMPARE_GATHER=1 --entrypoint bash "$img" -lc "cd /tmp;python3 /probe/gather_wave_ab.py /probe/$f /results/prefill.json" > "$out/stdout" 2> "$out/stderr"
test -s "$out/prefill.json";npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
