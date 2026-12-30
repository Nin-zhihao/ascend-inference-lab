"""Full-resident versus production mapped pager on the two frozen all-hit routes."""

import hashlib, json, random, statistics, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from handoff_device_probe import layer, native


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    plan = Path("/probe/costs.rPn7yt/plan/schedule.json")
    assert (
        hashlib.sha256(plan.read_bytes()).hexdigest()
        == "fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da"
    )
    jobs = json.loads(plan.read_bytes())["all_hit"]
    assert {(j["layer"], j["rows"]) for j in jobs} == {(20, 8), (20, 16)}
    obj, full = layer(20)
    obj.keep_prefill = True
    obj.gather_prefill = True
    obj.bulk_prefill = False
    obj.ring = None
    rng = random.Random(811)
    try:
        with Path("/results/cells.jsonl").open("x") as out:
            for j in jobs:
                f = Path("/probe/route-fixtures-base.aybRML") / j["file"]
                assert hashlib.sha256(f.read_bytes()).hexdigest() == j["fixture_sha"]
                t = torch.load(f, weights_only=True)
                x = t["x"].npu()
                ids = t["ids"].int().npu()
                w = t["weights"].npu()
                tk = SimpleNamespace(topk_ids=ids, topk_weights=w)
                expected = t["output"].npu()
                ops = {
                    "base": lambda: native(x, ids, w, full),
                    "paged": lambda: obj(x, tk),
                }
                # First call admits every required expert. Repeated frozen calls must
                # then have zero page-ins, including inside both recorded graphs.
                ops["paged"]()
                torch.npu.synchronize()
                ops["paged"]()
                torch.npu.synchronize()
                assert obj.cnt.item() == 0
                graphs = {}
                values = {}
                for arm, fn in ops.items():
                    fn()
                    torch.npu.synchronize()
                    graphs[arm] = torch.npu.NPUGraph()
                    with torch.npu.graph(graphs[arm]):
                        values[arm] = fn()
                for mode in ("eager", "graph"):
                    samples = {a: [] for a in ops}
                    for rep in range(110):
                        order = list(ops)
                        rng.shuffle(order)
                        for arm in order:
                            torch.npu.synchronize()
                            begin = time.perf_counter_ns()
                            if mode == "graph":
                                graphs[arm].replay()
                                v = values[arm]
                            else:
                                v = ops[arm]()
                            torch.npu.synchronize()
                            span = (time.perf_counter_ns() - begin) / 1000
                            assert torch.equal(v, expected) and obj.cnt.item() == 0
                            if rep >= 10:
                                samples[arm].append(span)
                    med = {k: statistics.median(v) for k, v in samples.items()}
                    row = dict(
                        **j,
                        mode=mode,
                        raw_us=samples,
                        p50_us=med,
                        p95_us={
                            k: float(np.percentile(v, 95)) for k, v in samples.items()
                        },
                        overhead_ratio=med["paged"] / med["base"] - 1,
                        logical_bytes=0,
                        whole_model=False,
                    )
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                del graphs, values
    finally:
        torch.npu.synchronize()
        obj.host.clear()
        for b in reversed(obj.banks):
            b.close()


if __name__ == "__main__":
    main()
