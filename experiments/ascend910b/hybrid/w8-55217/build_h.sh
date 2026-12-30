#!/usr/bin/env bash
set -euo pipefail
cd /home/labuser/workspace/strata-w8-55217
out=$(mktemp -d h-w8-build.XXXXXX);sha=$(git -C sglang-hybrid rev-parse HEAD); base=sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802
test "$(sudo -n docker image inspect -f '{{.Id}}' strata-local/b0-w8:9bb457f08c8f)" = "$base"
mkdir "$out/context";git -C sglang-hybrid diff --name-only 8993f790be4cb25a955d90c9cde6882d2dcddb99 "$sha" -- python/sglang > "$out/files";while IFS= read -r name; do [[ $name == python/sglang/* ]]; mkdir -p "$out/context/$(dirname "$name")"; git -C sglang-hybrid show "$sha:$name" > "$out/context/$name";done < "$out/files";cp Dockerfile.h "$out/context/Dockerfile"; echo "$sha" > "$out/source"; (cd "$out/context" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$out/sha256"
sudo -n docker build --pull=false --network=none --iidfile "$out/image.id" --build-arg BASE_IMAGE=strata-local/b0-w8:9bb457f08c8f --build-arg SOURCE_SHA="$sha" "$out/context" > "$out/build.log" 2>&1
sudo -n docker image inspect "$(cat "$out/image.id")" > "$out/image.json"; echo "$out"
