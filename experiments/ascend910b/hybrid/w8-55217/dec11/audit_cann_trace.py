"""Read a recovered CANN trace with local-origin timestamps for interval arithmetic."""

import argparse, collections, gzip, hashlib, json
from decimal import Decimal
from pathlib import Path


def union(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    return sum(b - a for a, b in merged)


def analyze(path):
    b = gzip.decompress(path.read_bytes())
    raw = json.loads(b)
    events = raw["traceEvents"] if isinstance(raw, dict) else raw
    lanes = {e["pid"]: e["args"]["name"] for e in events if e["name"] == "process_name"}
    groups = collections.defaultdict(list)
    origin = min(
        Decimal(str(e["ts"])) for e in events if e.get("ph") == "X" and e.get("dur")
    )
    start = None
    end = None
    for e in events:
        if e.get("ph") != "X" or not e.get("dur"):
            continue
        lo = float(Decimal(str(e["ts"])) - origin)
        hi = lo + float(e["dur"])
        start = lo if start is None else min(start, lo)
        end = hi if end is None else max(end, hi)
        lane = lanes.get(e["pid"])
        name = e["name"]
        key = None
        if lane == "CANN" and name in (
            "AscendCL@aclrtMemcpy",
            "AscendCL@aclrtMemcpyAsync",
        ):
            key = name.split("@")[1]
        elif lane == "CANN" and "synchronize" in name.lower():
            key = "host_sync"
        elif lane == "Ascend Hardware":
            key = "device_copy" if "memcpy" in name.lower() else "device_other"
        if key:
            groups[key].append((lo, hi))
    stats = {
        k: dict(n=len(t), sum_us=sum(b - a for a, b in t), union_us=union(t))
        for k, t in groups.items()
    }
    host = groups["aclrtMemcpy"]
    hardware = groups["device_copy"] + groups["device_other"]
    overlap = max(0, union(host) + union(hardware) - union(host + hardware))
    return dict(
        source_sha=hashlib.sha256(b).hexdigest(),
        all_complete_event_span_us=end - start,
        groups=stats,
        host_sync_memcpy_overlapping_recorded_hardware_us=overlap,
        scope="One 1K-to-8 profiled eager mapped request window, including profiler effects. Host API duration includes wait; DMA device bytes not attributed. Lanes can overlap. No conversion of API time to speedup.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(a.trace), indent=2))
