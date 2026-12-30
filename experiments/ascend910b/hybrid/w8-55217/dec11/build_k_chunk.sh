#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d k-chunk-build.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
old=3b528daedaa51ce89df3154dcc0159584c942d2b; stock=sha256:4e9dce26595b90e8b4538863619401599fab5aa71e720a9104ac7353fd56b632
f=python/sglang/srt/hardware_backend/npu/moe/strata_cpu/w8_cpu_layer.py
# A temporary git index makes a descendant commit without changing any checkout.
export GIT_INDEX_FILE="$PWD/$out/tempindex";git -C sglang-cpu read-tree "$old";git -C sglang-cpu show "$old:$f" > "$out/w8_cpu_layer.py";python3 patch_k_chunk.py "$out/w8_cpu_layer.py";blob=$(git -C sglang-cpu hash-object -w "$PWD/$out/w8_cpu_layer.py");git -C sglang-cpu update-index --cacheinfo "100644,$blob,$f";tree=$(git -C sglang-cpu write-tree);sha=$(git -C sglang-cpu -c user.name='Strata Experiments' -c user.email='strata@localhost' commit-tree "$tree" -p "$old" -m 'Allow opt-in bounded prefill route grouping for ModelSlim W8');git -C sglang-cpu update-ref "refs/heads/strata/dec11-${out##*.}" "$sha" 0000000000000000000000000000000000000000;unset GIT_INDEX_FILE
echo "$sha" > "$out/source";git -C sglang-cpu diff "$old" "$sha" > "$out/chunk.patch";mkdir "$out/context";cp "$out/w8_cpu_layer.py" "$out/context/"
cat > "$out/context/Dockerfile" <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_SHA
LABEL org.strata.source=${SOURCE_SHA}
COPY w8_cpu_layer.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/strata_cpu/w8_cpu_layer.py
EOF
sudo -n docker build --network none --pull=false --build-arg BASE_IMAGE="$stock" --build-arg SOURCE_SHA="$sha" --iidfile "$PWD/$out/image.id" "$out/context" > "$out/build.log" 2>&1
sudo -n docker image inspect "$(cat "$out/image.id")" > "$out/image.json";sha256sum "$out/chunk.patch" "$out/context/"* > "$out/SHA256SUMS"
