#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d h-hot-projection.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
old=893c5f6ba3d6bec7971bc9c306c6b05b6aab1801; stock=sha256:2143060049f866db66c672d2f4867f9ad3647853a7b45c4cf627c6a72afaf58c
f=python/sglang/srt/hardware_backend/npu/moe/w8_hybrid_layer.py
# A temporary git index makes a descendant commit without changing any checkout.
export GIT_INDEX_FILE="$PWD/$out/tempindex";git -C sglang-hybrid read-tree "$old";git -C sglang-hybrid show "$old:$f" > "$out/w8_hybrid_layer.py";python3 patch_hot_projection.py "$out/w8_hybrid_layer.py";blob=$(git -C sglang-hybrid hash-object -w "$PWD/$out/w8_hybrid_layer.py");git -C sglang-hybrid update-index --cacheinfo "100644,$blob,$f";dir=${f%/*};extra=$(git -C sglang-hybrid hash-object -w "$PWD/hot_projection_w8.py");git -C sglang-hybrid update-index --add --cacheinfo "100644,$extra,$dir/hot_projection_w8.py";tree=$(git -C sglang-hybrid write-tree);sha=$(git -C sglang-hybrid -c user.name='Strata Experiments' -c user.email='strata@localhost' commit-tree "$tree" -p "$old" -m 'Capture bounded H1 hot projection while cold experts run outside graph');git -C sglang-hybrid update-ref "refs/heads/strata/dec11-${out##*.}" "$sha" 0000000000000000000000000000000000000000;unset GIT_INDEX_FILE
echo "$sha" > "$out/source";git -C sglang-hybrid diff "$old" "$sha" > "$out/hot-projection.patch";mkdir "$out/context";cp "$out/w8_hybrid_layer.py" hot_projection_w8.py "$out/context/"
cat > "$out/context/Dockerfile" <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_SHA
LABEL org.strata.source=${SOURCE_SHA}
COPY w8_hybrid_layer.py hot_projection_w8.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/
EOF
sudo -n docker build --network none --pull=false --build-arg BASE_IMAGE="$stock" --build-arg SOURCE_SHA="$sha" --iidfile "$PWD/$out/image.id" "$out/context" > "$out/build.log" 2>&1
sudo -n docker image inspect "$(cat "$out/image.id")" > "$out/image.json";sha256sum "$out/hot-projection.patch" "$out/context/"* > "$out/SHA256SUMS"
