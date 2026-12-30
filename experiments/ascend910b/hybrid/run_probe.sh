#!/usr/bin/env bash
set -eu
probe_dir=/home/labuser/workspace/strata-hybrid-20261207
image=${1:-quay.nju.edu.cn/ascend/vllm-ascend@sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b}
probe=${2:-env_probe.py}
case "$probe" in
  env_probe.py|kt_format_probe.py|kt_bf16_probe.py) ;;
  *) exit 2 ;;
esac
sudo -n docker run --rm --pull=never --device /dev/davinci0 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -e "STRATA_PROBE=$probe" -e "STRATA_PROBE_ARG=${3:-}" -e KT_EXTERNAL_NPU_REPORT_SUBSCRIBER=1 \
  -v /home/labuser/workspace/strata-910b-migration-20261203/models/w4-canonical:/model:ro \
  -v "$probe_dir:/probe:ro" --entrypoint /bin/bash "$image" -lc '
set -eu
cd /probe
echo "1309ce022afa0893c1f2d7995ad9b29b3e5f9283d4529735497d919d07527ff6  kt-avx2-probe.tar.xz" | sha256sum -c -
mkdir /tmp/kt-avx2
tar -xf kt-avx2-probe.tar.xz -C /tmp/kt-avx2
python3 -m pip install --no-deps gguf-0.19.0-py3-none-any.whl
if [[ "$STRATA_PROBE" == kt_bf16_probe.py ]]; then
  echo "0036238fd6a8db3f5e979d5f2de2671fbea7257f191e149d5546c9bb556923d7  cold4.safetensors" | sha256sum -c -
fi
PYTHONPATH=/tmp/kt-avx2 timeout 75 python3 -X faulthandler -u "/probe/$STRATA_PROBE" ${STRATA_PROBE_ARG:+"$STRATA_PROBE_ARG"}'
