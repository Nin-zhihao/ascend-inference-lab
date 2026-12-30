#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d h-router-avx2.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
repo=sglang-hybrid;base=$(cat h-compact-build.2nTjIC/image.id);old=$(cat h-compact-build.2nTjIC/source);[[ $old == 893c5f6b* && $base == sha256:2143060049f8* ]]
srcdir=python/sglang/srt/hardware_backend/npu/moe/strata_cpu;mkdir "$out/context";cp router_quant_avx2.{cc,py} "$out/context/";git -C "$repo" show "$old:$srcdir/cpu_executor.py" > "$out/context/cpu_executor.py"
python3 - "$out/context/cpu_executor.py" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]);s=p.read_text();x='        self.fn=self.lib.w8_grouped;';assert s.count(x)==1
p.write_text(s.replace(x,'''        if os.environ.get('STRATA_K_AVX2_INPUT_QUANT') == '1':
            if self.input_quant is not router_input_quant:
                raise ValueError('AVX2 input kernel requires the calibrated router mode')
            from .router_quant_avx2 import Avx2RouterQuant
            self.input_quant = Avx2RouterQuant()
'''+x))
PY
export GIT_INDEX_FILE="$PWD/$out/index";git -C "$repo" read-tree "$old"
for f in cpu_executor.py router_quant_avx2.cc router_quant_avx2.py;do blob=$(git -C "$repo" hash-object -w "$PWD/$out/context/$f");git -C "$repo" update-index --add --cacheinfo "100644,$blob,$srcdir/$f";done
tree=$(git -C "$repo" write-tree);sha=$(git -C "$repo" -c user.name='Strata Experiments' -c user.email='strata@localhost' commit-tree "$tree" -p "$old" -m 'Evaluate calibrated AVX2 BF16 to INT8 input quantization');branch="refs/heads/strata/dec11-${out##*.}";git -C "$repo" update-ref "$branch" "$sha" 0000000000000000000000000000000000000000;unset GIT_INDEX_FILE
echo "$sha" > "$out/source";git -C "$repo" diff "$old" "$sha" > "$out/router.patch";git -C "$repo" bundle create "$PWD/$out/router.bundle" "$branch" "^$old"
cat > "$out/context/Dockerfile" <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_SHA
LABEL org.strata.source=${SOURCE_SHA}
COPY cpu_executor.py router_quant_avx2.py router_quant_avx2.cc /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/
RUN cd /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu && g++ -O3 -mavx2 -fno-fast-math -fPIC -shared router_quant_avx2.cc -o router_quant_avx2.so
EOF
sudo -n docker build --network none --pull=false --build-arg BASE_IMAGE="$base" --build-arg SOURCE_SHA="$sha" --iidfile "$PWD/$out/image.id" "$out/context" > "$out/build.log" 2>&1
sha256sum "$out/router.patch" "$out/context/"* > "$out/SHA256SUMS"
sudo -n docker run --rm --network none --pull=never --cpus 1 --memory 512m --memory-swap 512m --entrypoint python3 -v "$PWD/verify_router_quant_avx2.py:/tmp/check.py:ro" "$(cat "$out/image.id")" /tmp/check.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/router_quant_avx2.so > "$out/host-parity.json"
