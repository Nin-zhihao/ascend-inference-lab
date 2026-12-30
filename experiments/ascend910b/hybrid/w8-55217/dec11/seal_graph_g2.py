"""Seal all G2 data needed for independent recomputation after six successful processes."""

from pathlib import Path
import hashlib, json, tarfile, sys

q = Path(sys.argv[1])
assert (q / "exit").read_text().strip() == "0"
order = [line.split() for line in (q / "order").read_text().splitlines()]
assert [role for role, r in order] == [
    "graph-base",
    "graph-gather",
    "graph-gather",
    "graph-base",
    "graph-base",
    "graph-gather",
]
assert len({r for role, r in order}) == 6
names = [
    "launch.sh",
    "container.json",
    "expert-storage.jsonl",
    "pool-storage.json",
    "allocator-window.jsonl",
    "board-window.jsonl",
    "cgroup.jsonl",
    "process-memory.jsonl",
    "g2-window.json",
    "g2-output-ids.json",
    "modes.jsonl",
    "ordered-steps.jsonl",
    "npu-before.txt",
    "npu-after.txt",
]
paths = [Path(r) / f for role, r in order for f in names]
paths += [
    q / "exit",
    q / "result.json",
    q / "order",
    *[q / f"contrast-{i}.json" for i in range(1, 6)],
    Path("verify_graph_g2.py"),
    Path("host-budget.2nejYv/plan.json"),
]
target = q / "graph-g2-audit.tgz"
manifest = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
with tarfile.open(target, "w:gz") as archive:
    for f in paths:
        archive.add(f, arcname=str(f), recursive=False)
(q / "graph-g2-seal.json").write_text(
    json.dumps(
        dict(
            archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            files=manifest,
        ),
        indent=2,
    )
)
