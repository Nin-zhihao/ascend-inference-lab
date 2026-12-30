"""Recompute the frozen Graph-gather identity and diagnostic scores from archived runs."""

import hashlib, json, re
from pathlib import Path

p = Path(__file__).resolve().parents[1]
e = p / "evidence"
q = e / "v2-dec11-qualification"
g = q / "g1-candidate.AON4iz"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


build = e / "p-graph-build.GW3xe9"
cfg = read(g / "container.json")[0]
plan = e / "host-budget.2nejYv" / "plan.json"
slots = read(plan)["slots"]
env = set(cfg["Config"]["Env"])
smoke = read(q / "gather-graph.SVViTe/graph.json")
args = cfg["Config"]["Cmd"][-1]
log = (g / "server.log").read_text(encoding="utf-8")
assert "'speculative_algorithm': None" in log and "--speculative" not in args
assert (
    cfg["Image"] == (build / "image.id").read_text().strip()
    and cfg["HostConfig"]["Memory"] == cfg["HostConfig"]["MemorySwap"] == 48 * 2**30
    and sum(slots) == smoke["actual_slots"] == 6400
    and len(slots) == 40
)
assert {
    "STRATA_W8_GATHER_WAVE=1",
    "STRATA_W8_DEVICE_PAGER=1",
    "STRATA_W8_SLOT_PLAN_SHA256=" + sha(plan),
} <= env
assert (
    smoke["observed_decode_rows"] == list(range(1, 17))
    and "--cuda-graph-bs-decode " + " ".join(map(str, range(1, 17))) in args
)
files = sorted((g / "g1").glob("*/dispatch.jsonl"))
assert len(files) == 300
for f in files:
    rows = [json.loads(i) for i in f.read_bytes().splitlines()]
    assert (
        [x["step"] for x in rows] == list(range(32))
        and rows[0]["mode"] == "EXTEND"
        and not rows[0]["replayed"]
        and all(x["replayed"] and x["mode"] == "DECODE" for x in rows[1:])
    )
weights = dict(
    (n, h)
    for h, n in re.findall(
        r"\b([0-9a-f]{64})\s+(\S+)",
        (p / "preflight/weight-sha256.txt").read_text(encoding="utf-8").splitlines()[0],
    )
)
assert (
    len(weights) == 12
    and weights["quant_model_weights.safetensors.index.json"]
    == read(plan)["checkpoint_index_sha"]
)
score = read(q / "qualification-dec11.feYQS2/gather-verification.json")
assert score["passed"] and score["reference_steps"] == 9600
arms = {a["role"]: a for a in read(q / "gather-graph.SVViTe/summary.json")["arms"]}
assert all(x["observed"]["graph_steps"] == 639 for x in arms.values())
rate = lambda arm: arms[arm]["tok_s"]
k = q / "concurrency-ladder-cpu-cal.gMfczi"
cell = read(k / "cells/1024-128-c4/summary.json")
assert (
    cell["ok"] == 0
    and cell["attempted"] == 30
    and "Scheduler watchdog timeout" in (k / "server.log").read_text(encoding="utf-8")
)
result = dict(
    image=cfg["Image"],
    source=(build / "source").read_text().strip(),
    patch_sha256=sha(build / "gather-wave.patch"),
    weights=weights,
    slot_plan_sha256=sha(plan),
    slots=slots,
    launch_sha256=sha(g / "launch.sh"),
    launch=args,
    model_mount=next(m for m in cfg["Mounts"] if m["Destination"] == "/model"),
    host_backend="registered mapped host bank; gather-wave prefill; device pager decode",
    host_bank_bytes=smoke["host_bank_bytes"],
    mtp_paging="disabled; unmeasured/unsupported in this change",
    observed_decode_rows=smoke["observed_decode_rows"],
    formal_prefill_eager=300,
    formal_decode_replayed=300 * 31,
    g1=score,
    quick_c8_tps={k: v["tok_s"] for k, v in arms.items()},
    gather_over_mapped=rate("graph-gather") / rate("graph-mapped"),
    gather_over_resident=rate("graph-gather") / rate("graph-base"),
    cpu_c4_watchdog=dict(succeeded=0, attempted=30, throughput=None),
    formal_g2_this_identity=None,
    formal_g3=None,
)
print(json.dumps(result, indent=2))
