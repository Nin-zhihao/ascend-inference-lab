"""Check K/P fixture identities before publishing same-process crossover results."""

from pathlib import Path
import argparse, hashlib, json, statistics


def report(plan, measured):
    seal = hashlib.sha256(plan.read_bytes()).hexdigest()
    if seal != "fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da":
        raise ValueError("different frozen schedule")
    expected = {j["fixture_sha"]: j for j in json.loads(plan.read_bytes())["measure"]}
    rows = [json.loads(x) for x in measured.read_bytes().splitlines()]
    assert len(rows) == len(expected) == 60 and {r["fixture_sha"] for r in rows} == set(
        expected
    )
    stats = {}
    for r in rows:
        assert all(r[k] == v for k, v in expected[r["fixture_sha"]].items())
        assert (
            r["slots"] == 128
            and r["workers"] == 4
            and r["bytes"] == 3164160 * r["unique_cold"]
            and set(r["raw_us"]) == {"cpu-eager", "mapped-eager", "mapped-graph"}
        )
        for k, v in r["raw_us"].items():
            assert (
                len(v) == 100
                and all(x > 0 for x in v)
                and statistics.median(v) == r["p50_us"][k]
            )
        assert all(0 <= x for x in r["max_abs"].values())
    for split in ("tune", "heldout"):
        for c in (8, 16):
            rr = [r for r in rows if (r["split"], r["rows"]) == (split, c)]
            assert len(rr) == 15
            for back in ("mapped-eager", "mapped-graph"):
                ratios = [r["p50_us"][back] / r["p50_us"]["cpu-eager"] for r in rr]
                wins = [r for r, v in zip(rr, ratios) if v > 1]
                stats[f"{split}-C{c}-CPU_vs_{back}"] = dict(
                    k_wins=len(wins),
                    n=len(rr),
                    median_paired_speedup=statistics.median(ratios),
                    k_winning_fixtures=[
                        {
                            "layer": r["layer"],
                            "step": r["step"],
                            "cold_routes": r["cold_routes"],
                            "unique_miss": r["unique_cold"],
                        }
                        for r in wins
                    ],
                )
    return dict(
        scope="100 warm repetitions per arm per fixed route, not end-to-end throughput; eager versus eager and deployable eager CPU versus graph P are distinct comparisons.",
        schedule_sha256=seal,
        raw_sha256=hashlib.sha256(measured.read_bytes()).hexdigest(),
        comparisons=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("measured", type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.plan, a.measured), indent=2))
