"""Integrate NPU-board power only for a complete, time-bracketed service cell."""

import argparse, bisect, json, math
from pathlib import Path


def measure(samples, cell):
    rows = [
        json.loads(line) for line in (cell / "requests.jsonl").read_bytes().splitlines()
    ]
    summary = json.loads((cell / "summary.json").read_bytes())
    assert (
        rows
        and len(rows) == summary["attempted"] == summary["ok"]
        and all(r["ok"] for r in rows)
    )
    start = min(r["start"] for r in rows)
    end = max(r["end"] for r in rows)
    assert math.isclose(end - start, summary["wall_s"])
    times = [(r["begin"] + r["end"]) / 2 for r in samples]
    assert all(a < b for a, b in zip(times, times[1:]))
    a = bisect.bisect_right(times, start) - 1
    b = bisect.bisect_left(times, end)
    result = dict(
        window_s=end - start,
        output_tokens=sum(r["received"] for r in rows),
        scope="NPU board only; wall clock includes prefill/scheduling, excludes CPU and host energy.",
    )
    if a < 0 or b == len(samples):
        return dict(**result, measured=False, reason="request window not bracketed")
    subset = samples[a : b + 1]
    t = times[a : b + 1]
    largest_gap = max(y - x for x, y in zip(t, t[1:]))
    max_query = max(r["end"] - r["begin"] for r in subset)
    result.update(samples=len(t), max_gap_s=largest_gap, max_query_s=max_query)
    if (
        largest_gap > 6
        or max_query > 2
        or any(
            "watts" not in r or not math.isfinite(r["watts"]) or r["watts"] <= 0
            for r in subset
        )
    ):
        return dict(
            **result,
            measured=False,
            reason="sample error or insufficient time resolution",
        )
    joules = 0
    for left, right, r, s in zip(t, t[1:], subset, subset[1:]):
        x = max(start, left)
        y = min(end, right)
        slope = (s["watts"] - r["watts"]) / (right - left)
        joules += (y - x) * (r["watts"] + slope * ((x + y) / 2 - left))
    return dict(
        **result,
        measured=True,
        estimated_board_joules=joules,
        avg_board_W=joules / (end - start),
        committed_tokens_per_board_joule=result["output_tokens"] / joules,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("power", type=Path)
    p.add_argument("cells", type=Path, nargs="+")
    args = p.parse_args()
    data = [json.loads(s) for s in args.power.read_bytes().splitlines()]
    print(json.dumps({str(c): measure(data, c) for c in args.cells}, indent=2))
