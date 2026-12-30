"""Compare cache policies from a single run's layer-step JSONL trace.

Each row defines layer, phase (prefill/mixed/decode), experts (actual logical
IDs, repeats allowed), num_experts, and expert_bytes (physical bytes).
Prefill/mixed and over-capacity rows bypass slots. The shared fallback can
reuse rows only while the same layer owns it; bytes in slots are unavailable
to that fallback. Belady is a policy comparison on the cacheable subset.
"""

import argparse
from collections import Counter, defaultdict, deque
import json


POLICIES = ("lru", "lfu_decay", "fixed_hot", "belady")


def read_trace(path):
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def replay(rows, slots, policy, *, training=(), decay_steps=32, prefix=()):
    if slots < 1 or decay_steps < 1 or policy not in POLICIES:
        raise ValueError("invalid cache policy or budget")
    hot = defaultdict(Counter)
    if policy == "fixed_hot":
        for row in training:
            hot[row["layer"]].update(set(row["experts"]))
        if not hot or training is rows or training == rows:
            raise ValueError("fixed_hot requires a separate training trace")
    future = defaultdict(deque)
    layout = {}
    prefix_len = len(prefix)
    rows = list(prefix) + list(rows)
    def cacheable(row, demand):
        return row['phase'] == 'decode' and demand <= slots

    for step, row in enumerate(rows):
        layer, count, size = row["layer"], row["num_experts"], row["expert_bytes"]
        if size <= 0 or count <= 0 or layout.setdefault(layer, (count, size)) != (count, size):
            raise ValueError(f"invalid or changing layout for layer {layer}")
        need = set(row["experts"])
        for expert in need:
            if not 0 <= expert < count:
                raise ValueError(f"invalid expert ID {expert} for layer {layer}")
            if policy == "belady" and cacheable(row, len(need)):
                future[layer, expert].append(step)

    cache = defaultdict(set)
    last = defaultdict(dict)
    frequ = defaultdict(dict)
    phases = defaultdict(Counter)
    fallback_layer = None
    fallback_ids = set()
    moved_per_layer = defaultdict(set)
    for step, row in enumerate(rows):
        layer, phase, size = row["layer"], row["phase"], row["expert_bytes"]
        need = set(row["experts"])
        resident = cache[layer]
        counts = phases[phase] if step >= prefix_len else Counter()
        moved_previously = moved_per_layer[layer]
        counts["unique_demand"] += len(need)
        if not cacheable(row, len(need)):
            counts['fallback_steps'] += 1
            if len(need) > slots:
                counts['over_capacity_steps'] += 1
            if fallback_layer != layer:
                fallback_layer = layer
                fallback_ids.clear()
                counts['legacy_h2d_bytes'] += row['num_experts'] * size
            moved = need - fallback_ids
            counts['demand_h2d_bytes'] += len(moved) * size
            counts['repeat_demand_h2d_bytes'] += len(moved & moved_previously) * size
            moved_previously.update(moved)
            fallback_ids.update(need)
            continue
        counts["hits"] += len(need & resident)
        miss = need - resident
        counts["misses"] += len(miss)
        counts["demand_h2d_bytes"] += len(miss) * size
        counts['repeat_demand_h2d_bytes'] += len(miss & moved_previously) * size
        moved_previously.update(miss)
        counts["legacy_h2d_bytes"] += len(miss) * size
        for expert in need:
            if policy == "belady":
                future[layer, expert].popleft()
            score, previous = frequ[layer].get(expert, (0.0, step))
            frequ[layer][expert] = (score * 0.5 ** ((step - previous) / decay_steps) + 1, step)
            last[layer][expert] = step

        def priority(expert):
            if policy == "belady":
                next_uses = future[layer, expert]
                return -(next_uses[0] if next_uses else len(rows)), expert
            if policy == "lfu_decay":
                score, previous = frequ[layer][expert]
                return score * 0.5 ** ((step - previous) / decay_steps), expert
            if policy == "fixed_hot":
                return hot[layer][expert], last[layer][expert], expert
            return last[layer][expert], expert

        remove = max(len(resident | need) - slots, 0)
        victims = sorted(resident - need, key=priority)[:remove]
        assert len(victims) == remove
        resident.difference_update(victims)
        resident.update(need)
        counts["evictions"] += remove
    return {phase: dict(counts) for phase, counts in sorted(phases.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--training", required=True)
    parser.add_argument("--slots", type=int, nargs="+", default=[64, 128, 192])
    args = parser.parse_args()
    rows, training = read_trace(args.trace), read_trace(args.training)
    if not rows:
        parser.error("evaluation trace is empty")
    print(json.dumps({n: {policy: replay(rows, n, policy, training=training)
                         for policy in POLICIES} for n in args.slots}, indent=2))


if __name__ == "__main__":
    main()
