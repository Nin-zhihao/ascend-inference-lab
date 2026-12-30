"""Conditional on measured per-kernel bandwidth; different workload captures stay labelled."""

from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parents[1] / "evidence"
route_file = root / "paging-oracle/result.json"
profile_file = root / "timeline.JXeMBS/attribution.json"
service_file = root / "v2-dec11-qualification/gather-graph.SVViTe/summary.json"
read = lambda f: json.loads(f.read_bytes())
profiles = [v for v in read(profile_file)["rows"] if v["misses"]]
bandwidth = max(v["logical_GB_s_per_gather_interval"] for v in profiles)
rows = []
for concurrency in (8, 16):
    work = read(route_file)["by_workload"][f"heldout-c{concurrency}"]
    tokens = work["decode_steps"] * concurrency
    for policy in ("lru", "ideal"):
        byte_count = work[f"{policy}_rows"] * 3164160
        rows.append(
            dict(
                c=concurrency,
                policy=policy,
                steps=work["decode_steps"],
                logical_bytes=byte_count,
                payload_MiB_per_step=byte_count / work["decode_steps"] / 2**20,
                transfer_only_ms_per_step=byte_count
                / work["decode_steps"]
                / bandwidth
                / 1e6,
                logical_read_only_tok_s=tokens * 1e9 * bandwidth / byte_count,
            )
        )
base = next(v for v in read(service_file)["arms"] if v["role"] == "graph-base")["tok_s"]
for v in rows:
    if v["c"] == 8:
        v["GB_s_if_target_1p1x_short_screen_base"] = (
            v["logical_bytes"] / (8 * v["steps"]) * 1.1 * base / 1e9
        )
output = dict(
    model="Conditional arithmetic: measured logical GB/s from older isolated gather, no CPU experts or overlap, one output token per sequence per decode step, no prefill/compute; ideal paging sees future accesses. Rates are neither measured service throughput nor device limits. C8 target uses quick 1K/128, not G3.",
    source_sha256={
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (profile_file, route_file, service_file)
    },
    logical_GBs=bandwidth,
    screen_graph_base_C8=base,
    rows=rows,
)
print(json.dumps(output, indent=2))
