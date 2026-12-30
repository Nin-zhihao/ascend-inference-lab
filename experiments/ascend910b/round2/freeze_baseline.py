"""Hash first-round inputs without rewriting them; print a second-round manifest."""

import hashlib
import json
from pathlib import Path
import subprocess

from graph_launch import launch_plan


HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
ROOT = EXPERIMENT.parents[1]
EVIDENCE = EXPERIMENT / "evidence"
ORIGINAL = ROOT / "openspec/changes/strata-expert-cache-ascend910b"


def fingerprint(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": digest, "bytes": path.stat().st_size}


def main():
    env = json.loads((EVIDENCE / "environment.json").read_text(encoding="utf-8"))
    observed = json.loads((HERE / "host-preflight.json").read_text(encoding="utf-8"))
    head = subprocess.check_output(
        ["git", "-C", str(ROOT / "references/vllm-ascend-v030"), "rev-parse", "HEAD"], text=True
    ).strip()
    checks = {
        "source_sha": (head, env["image_runtime"]["source"]["vllm-ascend"]["sha"]),
        "image_id": (observed["image_id"], env["image"]["id"]),
        "driver_version": (observed["driver_version"], env["driver"].splitlines()[0].split("=", 1)[1]),
        "production_id": (observed["production_id"], env["production_container_id"]),
        "checkpoint_config": (observed["checkpoint_config"], env["checkpoint"]["config.json"]["sha256"]),
        "checkpoint_index": (observed["checkpoint_index"],
                             env["checkpoint"]["quant_model_weights.safetensors.index.json"]["sha256"]),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(f"baseline mismatch: {label}: {actual} != {expected}")
    paths = [ORIGINAL / "design.md", ORIGINAL / "tasks.md", ORIGINAL / "specs/routed-expert-offload/spec.md",
             EVIDENCE / "environment.json", HERE / "host-preflight.json",
             EVIDENCE / "strata-candidate-source.zip", EVIDENCE / "g1-frozen.json",
             EVIDENCE / "g1-frame-sources.json", EVIDENCE / "e3-b0-original-16-launch.json",
             EVIDENCE / "e3-candidate-10-launch.json", EVIDENCE / "e1-formal-graph-launch.json",
             EVIDENCE / "e4-diagnostic-audit.json", EVIDENCE / "e4-diagnostic-control-audit.json",
             EXPERIMENT / "window_remote.py", EXPERIMENT / "production_verify_remote.py"]
    paths.extend(sorted(EVIDENCE.glob("e3-b0-original-16-*-diagnostic-freeze.json")))
    manifest = {
        "baseline": {"ascend": head, "strata": "13eedf552417a6a791a7d13c6597e24300ee3a09",
                     "image": env["image"], "image_runtime": env["image_runtime"]},
        "verified_fingerprints": {name: pair[0] for name, pair in checks.items()},
        "frozen_checkpoint_files": env["checkpoint"],
        "rehash_full_shards_before_formal_runs": True,
        "inputs": [fingerprint(path) for path in paths],
        "graph_launch_examples": {
            f"C{n}-MTP{k}": launch_plan(n, k, 4096, "FULL_DECODE_ONLY")
            for n in (4, 8, 16, 24, 32) for k in (0, 1, 2)
        },
    }
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
