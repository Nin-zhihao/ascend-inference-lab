#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
q=service-qualification.WXjO1w
if ! bash run_k_quant_rounding.sh;then echo 'Dynamic quantization rounding test incomplete; see evidence.' >&2;fi
exec 7>"$q/registered-wave.lock";flock -n 7 || exit 1
[[ ! -e $q/registered-wave.started ]] || exit 0
k=$(cat "$q/k-prefill-diagnosis.started");test "$(cat "$k/exit")" = 0;f=$(cat "$k/fixtures");[[ $f =~ ^k-prefill-base\.[a-zA-Z0-9]{6}$ ]]
out=$(mktemp -d registered-wave.XXXXXX);echo "$out" > "$q/registered-wave.started";trap 'echo "$?" > "$out/exit"' EXIT
b=p-graph-build.ZSyG9l;img=$(cat "$b/image.id");test "$(cat "$b/source")" = 6bfd13260503a6b7d9d93fdceec5624a0cb8be9c;test "$(sudo -n docker image inspect --format '{{index .Config.Labels "org.strata.source"}}' "$img")" = "$(cat "$b/source")"
npu-smi info > "$out/before";python3 check_npu_idle.py "$out/before";sha256sum "$f/prefill-l10.pt" "$b/registered-wave.patch" registered_wave_ab.py handoff_device_probe.py > "$out/input.sha256"
sudo -n docker run --rm --pull=never --network none --ulimit memlock=-1:-1 --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v "$PWD/g1-candidate.3hVkQW/store:/store:ro" -v "$PWD:/probe:ro" -v "$PWD/$out:/results" --entrypoint bash "$img" -lc "cd /tmp; python3 /probe/registered_wave_ab.py /probe/$f /results/prefill.json" > "$out/stdout" 2> "$out/stderr"
test -s "$out/prefill.json";npu-smi info > "$out/after";python3 check_npu_idle.py "$out/after"
