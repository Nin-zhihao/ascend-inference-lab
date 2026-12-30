"""Split already-completed client requests into TTFT and post-first-token time."""

import json, statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "evidence/v2-dec11-qualification"
results = {}
seals = set()
for role, arm in [
    ("base", "same-c8-graph-base.eLatxi"),
    ("gather", "same-c8-graph-gather.jedgue"),
]:
    path = root / arm
    manifest = json.loads((path / "manifest.json").read_bytes())
    seals.add(
        (manifest["population_sha"], manifest["client_sha"], manifest["input_sha"])
    )
    rows = sorted(
        (json.loads(x) for x in (path / "requests.jsonl").read_bytes().splitlines()),
        key=lambda x: x["seq"],
    )
    assert [v["seq"] for v in rows] == list(range(40)) and all(
        v["ok"]
        and v["received"] == 128
        and v["finish"] == "length"
        and v["usage"]["prompt_tokens"] == 1024
        for v in rows
    )
    start = min(v["start"] for v in rows)
    end = max(v["end"] for v in rows)
    last = json.loads((path / "summary.json").read_bytes())
    assert abs(5120 / (end - start) - last["committed_tok_s"]) < 1e-6
    results[role] = {"total_wall_s": end - start, "committed_tps": 5120 / (end - start)}
    for name, pop in [
        ("first_8_requests", rows[:8]),
        ("remaining_32_requests", rows[8:]),
    ]:
        spans = [v["events"][-1][0] - v["events"][0][0] for v in pop]
        gaps = [
            b[0] - a[0]
            for v in pop
            for a, b in zip(v["events"], v["events"][1:])
            if a[1] == b[1] == 1
        ]
        results[role][name] = dict(
            n=len(pop),
            median_ttft_s=statistics.median(v["ttft"] for v in pop),
            median_first_to_last_s=statistics.median(spans),
            median_interarrival_ms=1000 * statistics.median(gaps),
            single_token_intervals=len(gaps),
        )
assert len(seals) == 1
print(
    json.dumps(
        dict(
            scope="Client clocks per arm, free arrivals; TTFT includes queueing and prefill. Intervals are not phase attribution. First eight are by sequence ID.",
            population_sha=next(iter(seals))[0],
            arms=results,
        ),
        indent=2,
    )
)
