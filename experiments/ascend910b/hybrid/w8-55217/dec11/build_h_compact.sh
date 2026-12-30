#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d h-compact-build.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
old=37fc593ae2a91565d03d97894bde14e066f51680; stock=sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a
f=python/sglang/srt/hardware_backend/npu/moe/w8_hybrid_layer.py
# A temporary git index makes a descendant commit without changing any checkout.
export GIT_INDEX_FILE="$PWD/$out/tempindex";git -C sglang-hybrid read-tree "$old";git -C sglang-hybrid show "$old:$f" > "$out/w8_hybrid_layer.py";python3 patch_h_compact.py "$out/w8_hybrid_layer.py";blob=$(git -C sglang-hybrid hash-object -w "$PWD/$out/w8_hybrid_layer.py");git -C sglang-hybrid update-index --cacheinfo "100644,$blob,$f";tree=$(git -C sglang-hybrid write-tree);sha=$(git -C sglang-hybrid -c user.name='Strata Experiments' -c user.email='strata@localhost' commit-tree "$tree" -p "$old" -m 'Preserve native ordered finalize for serial H0 and compact H2 cold routes');git -C sglang-hybrid update-ref "refs/heads/strata/dec11-${out##*.}" "$sha" 0000000000000000000000000000000000000000;unset GIT_INDEX_FILE
echo "$sha" > "$out/source";git -C sglang-hybrid diff "$old" "$sha" > "$out/compact.patch";mkdir "$out/context";cp "$out/w8_hybrid_layer.py" "$out/context/"
cat > "$out/context/Dockerfile" <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_SHA
LABEL org.strata.source=${SOURCE_SHA}
COPY w8_hybrid_layer.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/w8_hybrid_layer.py
EOF
sudo -n docker build --network none --pull=false --build-arg BASE_IMAGE="$stock" --build-arg SOURCE_SHA="$sha" --iidfile "$PWD/$out/image.id" "$out/context" > "$out/build.log" 2>&1
sudo -n docker image inspect "$(cat "$out/image.id")" > "$out/image.json";sha256sum "$out/compact.patch" "$out/context/"* > "$out/SHA256SUMS"
