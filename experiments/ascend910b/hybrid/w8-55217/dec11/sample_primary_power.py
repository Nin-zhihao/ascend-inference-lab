"""Sample physical board power for the lifetime of one verified experiment runner."""

import json, os, re, select, subprocess, sys, time
from pathlib import Path

pid = int(sys.argv[1])
fd = os.pidfd_open(pid)
argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
if argv[:2] not in ([b"bash", b"qualify_graph_primary.sh"], [b"bash", b"qualify_graph_primary_chunk16k.sh"]):
    raise ValueError(f"unexpected runner: {argv[:2]!r}")
poll = select.poll()
poll.register(fd, select.POLLIN)
# The chunk16k parent writes the output directory to this log after flock returns.
if len(sys.argv) == 4:
    launch_log = Path(sys.argv[3])
    expected = re.compile(r"graph-primary-chunk16k\.[A-Za-z0-9]{6}")
    if argv[1] != b"qualify_graph_primary_chunk16k.sh":
        raise ValueError("start marker only supported for chunk16k runner")
    while not poll.poll(0):
        if any(expected.fullmatch(line) and Path(line).is_dir()
               for line in launch_log.read_text().splitlines()):
            break
        poll.poll(1000)
with Path(sys.argv[2]).open("x", buffering=1) as output:
    while not poll.poll(0):
        begin = time.monotonic()
        try:
            data = subprocess.check_output(
                ["npu-smi", "info", "-t", "power", "-i", "0"], timeout=3, text=True
            )
            reading = re.search(
                r"^\s*NPU Real-time Power\(W\)\s*:\s*([\d.]+)\s*$", data, re.M
            )
            w = float(reading[1])
            assert w > 0
            record = {"watts": w}
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            AssertionError,
        ) as exc:
            record = {"error": str(exc)}
        record.update(begin=begin, end=time.monotonic(), unix=time.time())
        print(json.dumps(record), file=output)
        if poll.poll(2000):
            break
os.close(fd)
