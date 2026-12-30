#!/bin/bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d g6-inspect-build.XXXXXX);echo "$out";trap 'echo $? > "$out/exit"' EXIT
stock=sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b
f=/vllm-workspace/vllm/vllm/model_executor/models/registry.py
mkdir "$out/context";cid=$(sudo -n docker create --network none --entrypoint true "$stock");sudo -n docker cp "$cid:$f" "$out/original.py";sudo -n docker rm "$cid" >/dev/null
python3 make_g6_inspect_init.py "$out/original.py" "$out/context/registry.py";python3 -m py_compile "$out/context/registry.py"
diff -u --label stock/registry.py --label candidate/registry.py "$out/original.py" "$out/context/registry.py" > "$out/inspect.patch" || test "$?" = 1
cat > "$out/context/Dockerfile" <<'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG PATCH_SHA
LABEL org.strata.g6-inspector-patch=${PATCH_SHA}
COPY registry.py /vllm-workspace/vllm/vllm/model_executor/models/registry.py
EOF
sha=$(sha256sum "$out/inspect.patch"|cut -d' ' -f1);sudo -n docker build --network none --pull=false --build-arg BASE_IMAGE="$stock" --build-arg PATCH_SHA="$sha" --iidfile "$out/image.id" "$out/context" > "$out/build.log" 2>&1
img=$(cat "$out/image.id");test "$(sudo -n docker image inspect -f '{{index .Config.Labels "org.strata.g6-inspector-patch"}}' "$img")" = "$sha";sha256sum "$out/original.py" "$out/context/registry.py" "$out/context/Dockerfile" "$out/inspect.patch" > "$out/source.sha256"
