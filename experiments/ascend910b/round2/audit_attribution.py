"""Check equality only through a shared batch/position/token prefix; summarize traffic deltas."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def compare(left, right):
    a, b = load(left), load(right)
    result = {
        "matched_input_steps": 0,
        "compared_layers": 0,
        "first_layer_difference": None,
        "first_top1_difference": None,
        "first_logits_difference": None,
    }
    if not a or not b:
        raise ValueError("empty trace")
    for step, (x, y) in enumerate(zip(a, b)):
        # Full ordered input, positions and query lengths establish row identity for
        # these four distinct prompts through the first divergent sampled token.
        if [r.rsplit("-", 2)[1] for r in x["rows"]] != [
            r.rsplit("-", 2)[1] for r in y["rows"]
        ]:
            result["first_unmatched_input_step"] = step
            break
        if any(x[key] != y[key] for key in ("lengths", "inputs", "positions")):
            result["first_unmatched_input_step"] = step
            break
        assert len(x["layers"]) == len(y["layers"]) == 40
        result["matched_input_steps"] += 1
        for u, v in zip(x["layers"], y["layers"]):
            assert (
                u["layer"] == v["layer"]
                and u.get("slot_ok", True)
                and v.get("slot_ok", True)
            )
            result["compared_layers"] += 1
            keys = ["state"] if "state" in u or "state" in v else []
            changed = [
                key for key in keys + ["x", "ids", "weights", "moe"] if u[key] != v[key]
            ]
            if changed and result["first_layer_difference"] is None:
                result["first_layer_difference"] = {
                    "step": step,
                    "layer": u["layer"],
                    "fields": changed,
                    "left": u,
                    "right": v,
                }
        if x["logits"] != y["logits"] and result["first_logits_difference"] is None:
            result["first_logits_difference"] = step
        for row, (first, second) in enumerate(zip(x["top_ids"], y["top_ids"])):
            if first[0] != second[0] and result["first_top1_difference"] is None:
                result["first_top1_difference"] = {
                    "step": step,
                    "row": row,
                    "left": first,
                    "right": second,
                    "left_values": x["top_values"][row],
                    "right_values": y["top_values"][row],
                }
    result["step_counts"] = [len(a), len(b)]
    return result


def traffic(path, out):
    steps = load(path)
    all_rows = []
    sums = defaultdict(Counter)
    for index, step in enumerate(steps):
        assert len(step["layers"]) == 40
        for row in step["layers"]:
            h2d_bytes = row["fallback_h2d_bytes"] + row["slot_h2d_bytes"]
            assert row.get("direction_1", 0) == h2d_bytes
            assert row["reusable_bytes"] <= row["fallback_h2d_bytes"] + row.get(
                "direction_3", 0
            )
            sample = dict(
                step=index,
                prepare_to_logits_ns=step["end_logits_ns"] - step["start_ns"],
                **row,
            )
            if "worker_start_ns" in step:
                sample["worker_wall_ns"] = (
                    step["worker_end_ns"] - step["worker_start_ns"]
                )
                assert sample["worker_wall_ns"] >= sample["prepare_to_logits_ns"] > 0
            all_rows.append(sample)
            sums[row["phase"]].update(
                {
                    k: v
                    for k, v in row.items()
                    if k
                    not in (
                        "layer",
                        "phase",
                        "expert_bytes",
                        "layer_start_ns",
                        "layer_end_ns",
                    )
                }
            )
    with (out / "c8-layers.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in all_rows))))
        writer.writeheader()
        writer.writerows(all_rows)
    return {
        "phases": sums,
        "steps": len(steps),
        "worker_wall_ns": [
            s["worker_end_ns"] - s["worker_start_ns"]
            for s in steps
            if "worker_end_ns" in s
        ],
        "prepare_to_logits_ns": [s["end_logits_ns"] - s["start_ns"] for s in steps],
    }


def audit_d2d(path):
    from statistics import median

    keys = ["a1", "b1", "b2", "a2"]
    tokens = {}
    profiles = {}
    seconds = {}
    for key in keys:
        doc = load(path / (key + ".json"))
        choices = sorted(doc["response"]["choices"], key=lambda x: x["index"])
        tokens[key] = [c["token_ids"] for c in choices]
        assert all(len(ids) == 32 for ids in tokens[key]) and len(choices) == 8
        profiles[key] = [
            (s["lengths"], [r.rsplit("-", 2)[1] for r in s["rows"]])
            for s in load(path / (key + "-trace.json"))
        ]
        seconds[key] = doc["wall_s"]
    return {
        "equal_schedule": all(v == profiles["a1"] for v in profiles.values()),
        "equal_output": all(v == tokens["a1"] for v in tokens.values()),
        "seconds": seconds,
        "throughput_ratio": median(seconds[k] for k in ["a1", "a2"])
        / median(seconds[k] for k in ["b1", "b2"]),
        "verify": load(path / "a1-previous-variant.json"),
        "b1": load(path / "b2-previous-variant.json"),
        "b2": load(path / "a2-previous-variant.json"),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = {}
    if (root / "candidate/p-b-trace.json").exists():
        path = root / "candidate"

        def ids(label):
            return [
                x["token_ids"]
                for x in sorted(
                    load(path / (label + ".json"))["response"]["choices"],
                    key=lambda x: x["index"],
                )
            ]

        def schedule(label):
            return [
                (x["lengths"], [r.rsplit("-", 2)[1] for r in x["rows"]])
                for x in load(path / (label + "-trace.json"))
            ]

        for label in ("p-a", "p-b"):
            dest = root / label
            dest.mkdir(exist_ok=True)
            result[label] = traffic(path / (label + "-trace.json"), dest)
            result[label]["allocation"] = load(path / (label + "-allocation.json"))
        result["equal_output"] = ids("p-a") == ids("p-b")
        result["equal_schedule"] = schedule("p-a") == schedule("p-b")
        (root / "audit.json").write_text(json.dumps(result, indent=2))
        sys.exit(0)
    if (root / "candidate/traffic-trace.json").exists():
        result["traffic"] = traffic(root / "candidate/traffic-trace.json", root)
        result["d2d"] = audit_d2d(root / "candidate")
        (root / "audit.json").write_text(json.dumps(result, indent=2))
        sys.exit(0)
    for lhs, rhs in [
        ("stock/c4-a", "stock/c4-b"),
        ("candidate/c4-a", "candidate/c4-b"),
        ("stock/c4-a", "candidate/c4-a"),
        ("stock/c4-b", "candidate/c4-b"),
    ]:
        result[lhs + " vs " + rhs] = compare(
            root / (lhs + "-trace.json"), root / (rhs + "-trace.json")
        )
    if (root / "candidate/c8-trace.json").is_file():
        result["traffic"] = traffic(root / "candidate/c8-trace.json", root)
    (root / "audit.json").write_text(json.dumps(result, indent=2))
