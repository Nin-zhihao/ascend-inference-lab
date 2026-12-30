#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
board=$(realpath ..)
reuse=sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5
cpu=sha256:76ead107a660d0ff45c0fb102334e6807304622642d2d001081edca68d94c20a
hot=sha256:5989fb9e98678c37aef8a08f829c91d3dcf0459fcb094177b71d63ef9f445c15
out=$(mktemp -d build.XXXXXX)
echo "$out"
cp Dockerfile combined_forward.py combined_h1.py "$out"
# Read the runner from the frozen image itself. Keep the nonrunning extraction container for provenance.
cid=$(sudo -n docker create --entrypoint /bin/true "$reuse")
printf '%s\n' "$cid" > "$out/source-container.txt"
sudo -n docker cp "$cid:/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py" "$out/model_runner.frozen.py"
sudo -n docker cp "$cid:/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/moe/w8_paged_layer.py" "$out/w8_paged_layer.frozen.py"
python3 prepare_overlay.py "$out/w8_paged_layer.frozen.py" "$board/fused-gather.FxPJib/fused-primitive.patch" "$out/model_runner.frozen.py" "$out" > "$out/source.sha256"
sha256sum "$out/Dockerfile" "$out/source.sha256" > "$out/build.sha256"
sha=$(sha256sum "$out/source.sha256" | cut -d' ' -f1)
for target in pr h1; do
    arm=${target^^}
    sudo -n docker build --network none --pull=false --target "$target" \
        --build-arg BASE_REUSE="$reuse" --build-arg BASE_CPU="$cpu" --build-arg BASE_HOT="$hot" \
        --build-arg OVERLAY_SHA="$sha" --iidfile "$PWD/$out/$arm.image" "$out" > "$out/$arm.build.log" 2>&1
    image=$(cat "$out/$arm.image")
    sudo -n docker image inspect "$image" > "$out/$arm.inspect.json"
    cp "$out/$arm.image" "$arm.image.tmp"
    mv "$arm.image.tmp" "$arm.image"
done
