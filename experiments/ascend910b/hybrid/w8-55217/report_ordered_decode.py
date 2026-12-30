"""Separate scheduler decode observations from other time in the ordered C8 window."""
import argparse
import datetime
import hashlib
import json
import re
import statistics
from pathlib import Path

DECODE = re.compile(r'^\[([\d-]+ [\d:]+)\] Decode batch, #running-req: 8, .*?npu graph: False, gen throughput \(token/s\): ([\d.]+), #queue-req: 0')


def read_arm(root):
    meta = json.loads((root / "g2-window.json").read_text())
    events = []
    for line in (root / "server.log").read_text().splitlines():
        match = DECODE.match(line)
        if match:
            ts = datetime.datetime.fromisoformat(match[1]).replace(tzinfo=datetime.timezone.utc).timestamp()
            if meta["start"]-1 <= ts <= meta["end"]:
                events.append((ts, float(match[2])))
    assert len(events) == 64 and all(t >= s for (s,_),(t,_) in zip(events, events[1:]))
    middle = [rate for _,rate in events[16:48]]
    assert min(middle) > 0
    return dict(run=root.name, output_digest=meta["output_digest"],
                forward_digest=hashlib.sha256((root/"ordered-steps.jsonl").read_bytes()).hexdigest(),
                c8_decode_log_rows=len(events), inner_steps=len(middle),
                inner_decode_scheduler_tok_s=statistics.harmonic_mean(middle),
                wall_before_first_decode_log_s=events[0][0]-meta["start"],
                first_to_last_decode_log_s=events[-1][0]-events[0][0],
                wall_after_last_decode_log_s=meta["end"]-events[-1][0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    args = parser.parse_args()
    order = [line.split() for line in (args.series/"order.txt").read_text().splitlines()]
    assert [a for a,_ in order] == ["base","base","candidate","candidate","base","base","candidate"]
    records = [dict(arm=arm, **read_arm(args.series.parent/name)) for arm,name in order[1:]]
    assert len({r["output_digest"] for r in records}) == len({r["forward_digest"] for r in records}) == 1
    print(json.dumps(dict(records=records, medians={arm: {
        key: statistics.median(r[key] for r in records if r["arm"]==arm)
        for key in ("inner_decode_scheduler_tok_s","wall_before_first_decode_log_s","first_to_last_decode_log_s")
    } for arm in ("base","candidate")}, scope="Observed scheduler rate at steps 17-48, harmonic mean of equally sized C8 steps. "
       "Logs have one-second timestamp precision. The interval before first decode includes prefill, scheduling and first decode. "
       "Both runs have top2 and memory probes; this does not isolate a kernel, prefill time or client steady-state throughput."), indent=2))


if __name__ == "__main__":
    main()
