"""Committed-token rates in memory-instrumented G2 windows."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

ARM_ORDER = ["base", "candidate", "candidate", "base", "base", "candidate"]
IMAGES = {
    "base": "sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802",
    "candidate": "sha256:e8c178936cfb081f47ad2c971a20eb931da38cd9a931c1c29f898459979a7810",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    order = [s.split() for s in (args.series / "order.txt").read_text().splitlines()]
    ordered = all(name.startswith("g2-ordered-") for _, name in order)
    expected = (["base"] if ordered else []) + ARM_ORDER
    arms = [arm for arm, _ in order]
    assert arms and (arms == expected or args.partial and arms == expected[:len(arms)])
    records, seen = [], set()
    for arm, name in order:
        root = args.series.parent / name
        meta = json.loads((root / "g2-window.json").read_text())
        ids = json.loads((root / "g2-output-ids.json").read_text())
        assert len(ids) == 8 and all(len(x) == 64 for x in ids) and meta["success"]
        elapsed = meta["end"] - meta["start"]
        assert elapsed > 0 and meta["container_id"] not in seen and meta["image_id"] == IMAGES[arm]
        seen.add(meta["container_id"])
        committed = sum(map(len, ids))
        records.append(dict(arm=arm, run=name, seconds=elapsed, committed=committed,
                            tok_s=committed/elapsed, image_id=meta["image_id"],
                            input_digest=meta["input_digest"], output_digest=meta["output_digest"],
                            trace_sha256=hashlib.sha256((root/"ordered-steps.jsonl").read_bytes()).hexdigest() if ordered else None))
    assert len({r["input_digest"] for r in records}) == 1
    control = records.pop(0) if ordered else None
    pairs = []
    for i in range(0, len(records)-1, 2):
        couple = {r["arm"]: r for r in records[i:i+2]}
        base, cand = couple["base"], couple["candidate"]
        pairs.append(dict(base=base["run"], candidate=cand["run"], ratio=cand["tok_s"]/base["tok_s"],
                          same_ids=base["output_digest"] == cand["output_digest"],
                          same_forward_trace=(base["trace_sha256"] == cand["trace_sha256"]) if ordered else None))
    eligible = records[:2*len(pairs)]
    median = {k: statistics.median(r["tok_s"] for r in eligible if r["arm"] == k) for k in IMAGES} if pairs else {}
    print(json.dumps(dict(self_control=control, records=records, completed_pairs=pairs, median=median,
                          ratio=median["candidate"]/median["base"] if pairs else None,
                          matched_outputs=len({r["output_digest"] for r in records}) == 1 if records else None,
                          boundary="G2 aggregate 8 x (1024->64) with memory probes; ordered runs also capture top2. "
                                   "Medians include completed pairs only. No steady-state or G3 claim."), indent=2))


if __name__ == "__main__":
    main()
