"""Archive the ordered G2 inputs needed to independently recompute the comparisons."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

root = Path(sys.argv[1])
order = [line.split() for line in (root/"order.txt").read_text().splitlines()]
assert [r for r,_ in order] == ["base","base","candidate","candidate","base","base","candidate"]
assert json.loads((root/"result.json").read_text())["all_three_meet_threshold"]
members = [root/name for name in ("order.txt","result.json","observed-rates.json","decode-intervals.json")]
for _, name in order:
    run = root.parent/name
    for f in ("g2-window.json","g2-output-ids.json","ordered-steps.jsonl","pool-storage.json",
              "allocator-window.jsonl","board-window.jsonl","expert-storage.jsonl","cgroup.jsonl",
              "process-memory.jsonl","container.txt","launch.sh","server.log","npu-before.txt","npu-after.txt"):
        members.append(run/f)
for f in ("verify_g2.py","ordered_first_difference.py","report_g2_window_rate.py","report_ordered_decode.py"):
    members.append(root.parent/f)
archive = root/"ordered-g2-audit.tgz"
with tarfile.open(archive, "w:gz") as t:
    for f in members:
        t.add(f, arcname=str(f.relative_to(root.parent)),recursive=False)
print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)
