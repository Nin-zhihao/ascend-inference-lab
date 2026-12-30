#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
base=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
sha=12e12193ba30afcf91180ccbecf527aa5ded122d
out=$(mktemp -d pbuild.XXXXXX); ctx="$out/context"; mkdir "$ctx"
for f in paged_experts_npu.py paged_experts_npu_policy.py paged_experts_npu_gather.py acl_mapped_rows.py; do git -C sglang show "$sha:python/sglang/kernels/ops/moe/$f" > "$ctx/$f"; done
cp Dockerfile.p-primitives "$ctx/Dockerfile"; (cd "$ctx"; sha256sum *) > "$out/hashes"
tag=strata-local/b0-w8:9bb457f08c8f; docker=(sudo -n docker)
if "${docker[@]}" image inspect "$tag" >/dev/null 2>&1; then test "$("${docker[@]}" image inspect -f '{{.Id}}' "$tag")" = "$base"; else "${docker[@]}" tag "$base" "$tag"; fi
"${docker[@]}" build --network=none --pull=false --iidfile "$out/image.id" --build-arg BASE_IMAGE="$tag" --build-arg PAGING_SHA="$sha" "$ctx" > "$out/build.log" 2>&1
"${docker[@]}" image inspect "$(cat "$out/image.id")" > "$out/image.json"
"${docker[@]}" run --rm --pull=never --memory 48g --memory-swap 48g --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro --entrypoint bash "$(cat "$out/image.id")" -lc 'cd /tmp; python3 -c "import hashlib,importlib; names=[\"paged_experts_npu\",\"paged_experts_npu_gather\",\"paged_experts_npu_policy\",\"acl_mapped_rows\"]; mods=[importlib.import_module(\"sglang.kernels.ops.moe.\"+n) for n in names]; print(*[(m.__file__,hashlib.sha256(open(m.__file__,\"rb\").read()).hexdigest()) for m in mods],sep=chr(10))"' > "$out/imports.log" 2>&1
echo "$out"
