#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d p-reuse-prefill.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
old=8785ff9fd0650e4e821dda56db777be8a9d3d48d; stock=sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc
f=python/sglang/srt/hardware_backend/npu/moe/w8_paged_layer.py
# A temporary git index makes a descendant commit without changing any checkout.
export GIT_INDEX_FILE="$PWD/$out/tempindex";git -C sglang read-tree "$old";git -C sglang show "$old:$f" > "$out/w8_paged_layer.py";python3 patch_reuse_prefill.py "$out/w8_paged_layer.py";blob=$(git -C sglang hash-object -w "$PWD/$out/w8_paged_layer.py");git -C sglang update-index --cacheinfo "100644,$blob,$f";dir=${f%/*};extra=$(git -C sglang hash-object -w "$PWD/prefill_reuse_plan.py");git -C sglang update-index --add --cacheinfo "100644,$extra,$dir/prefill_reuse_plan.py";tree=$(git -C sglang write-tree);sha=$(git -C sglang -c user.name='Strata Experiments' -c user.email='strata@localhost' commit-tree "$tree" -p "$old" -m 'Reuse graph-owned physical W8 rows across eager prefill waves');git -C sglang update-ref "refs/heads/strata/dec11-${out##*.}" "$sha" 0000000000000000000000000000000000000000;unset GIT_INDEX_FILE
echo "$sha" > "$out/source";git -C sglang diff "$old" "$sha" > "$out/reuse-prefill.patch";mkdir "$out/context";cp "$out/w8_paged_layer.py" prefill_reuse_plan.py "$out/context/"
cat > "$out/context/Dockerfile" <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG SOURCE_SHA
LABEL org.strata.source=${SOURCE_SHA}
COPY w8_paged_layer.py prefill_reuse_plan.py /sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/
EOF
sudo -n docker build --network none --pull=false --build-arg BASE_IMAGE="$stock" --build-arg SOURCE_SHA="$sha" --iidfile "$PWD/$out/image.id" "$out/context" > "$out/build.log" 2>&1
sudo -n docker image inspect "$(cat "$out/image.id")" > "$out/image.json";sha256sum "$out/reuse-prefill.patch" "$out/context/"* > "$out/SHA256SUMS"
