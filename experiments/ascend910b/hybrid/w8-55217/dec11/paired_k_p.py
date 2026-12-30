"""Paired calibrated K vs paged eager and graph, identical initial physical slots per call."""

import hashlib, json, random, statistics, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np, torch, torch_npu
from handoff_device_probe import layer, native, paging
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor
from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_cpu_layer import W8CpuLayer

ROOT = Path("/probe")
plan = ROOT / "costs.rPn7yt/plan"
fixtures = ROOT / "route-fixtures-base.aybRML"


def seal(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    assert (
        seal(plan / "ranks.json")
        == "a9b49ce0d99056bfcad68c0d45d71c1bc188744d6e76cb2da26c5ae16552d0e7"
        and seal(plan / "schedule.json")
        == "fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da"
    )
    jobs = json.loads((plan / "schedule.json").read_bytes())["measure"]
    ranks = json.loads((plan / "ranks.json").read_bytes())["rankings"]
    assert len(jobs) == 60
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    cpu = CpuInt8Executor("/model")
    shuffle = random.Random(467)
    with (
        ThreadPoolExecutor(1) as dispatch,
        Path("/results/pairs.jsonl").open("x") as out,
    ):
        try:
            for lid in sorted({j["layer"] for j in jobs}):
                obj, full = layer(lid)
                hot = ranks[str(lid)][:128]
                rev = [hot.index(i) if i in hot else -1 for i in range(256)]
                opt = W8CpuLayer.__new__(W8CpuLayer)
                opt.fields = obj.fields
                opt.hot = set(hot)
                opt.calls = 0
                opt.cpu = cpu
                opt.layer = lid
                opt.dispatch = dispatch
                opt.table = torch.tensor(rev, dtype=torch.int32, device="npu")
                obj.ring = None
                obj.gather_prefill = True
                obj.bulk_prefill = False
                obj.keep_prefill = True
                owners = torch.tensor(hot, dtype=torch.int32, device="npu")
                reverse = opt.table
                age = torch.ones(128, dtype=torch.int32, device="npu")
                written = None

                def init_state():
                    nonlocal written
                    # Post-run page table identifies all changed physical rows. Restore
                    # exact W8 rows and both maps on the consumer stream outside timing.
                    current = obj.se.cpu().tolist() if written else [-1] * 128
                    for i, (old, e) in enumerate(zip(current, hot)):
                        if old != e:
                            for f, h in zip(obj.fields, obj.host):
                                paging.npu_copy_storage_h2d(
                                    f,
                                    h[e : e + 1],
                                    slot_offset=i,
                                    num_rows=1,
                                    non_blocking=True,
                                )
                    obj.se.copy_(owners)
                    obj.es.copy_(reverse)
                    obj.ages.copy_(age)
                    obj.step.fill_(1)
                    obj.cnt.zero_()
                    torch.npu.synchronize()
                    written = True

                try:
                    for job in [j for j in jobs if j["layer"] == lid]:
                        f = fixtures / job["file"]
                        assert seal(f) == job["fixture_sha"]
                        t = torch.load(f, weights_only=True)
                        x = t["x"].npu()
                        ii = t["ids"].int().npu()
                        ww = t["weights"].npu()
                        top = SimpleNamespace(topk_ids=ii, topk_weights=ww)
                        ref = native(x, ii, ww, full)
                        assert torch.allclose(
                            ref.cpu(), t["output"], atol=0.01, rtol=0.01
                        )
                        expected = job["unique_cold"]
                        assert expected == len(
                            set(ii.cpu().flatten().tolist()) - opt.hot
                        )
                        init_state()
                        obj(x, top)
                        torch.npu.synchronize()
                        init_state()
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            output = obj(x, top)
                        times = {
                            "cpu-eager": [],
                            "mapped-eager": [],
                            "mapped-graph": [],
                        }
                        delta = {}
                        cpu.packs.clear()
                        cpu.bytes = 0
                        for it in range(110):
                            order = list(times)
                            shuffle.shuffle(order)
                            for role in order:
                                init_state()
                                start = time.perf_counter_ns()
                                if role == "cpu-eager":
                                    y = opt(x, top)
                                elif role == "mapped-graph":
                                    graph.replay()
                                    y = output
                                else:
                                    y = obj(x, top)
                                torch.npu.synchronize()
                                us = (time.perf_counter_ns() - start) / 1000
                                if it >= 10:
                                    times[role].append(us)
                                if role.startswith("mapped"):
                                    assert obj.cnt.item() == expected
                                if it in (0, 109):
                                    assert (
                                        torch.allclose(y, ref, atol=0.01, rtol=0.01)
                                        and torch.isfinite(y).all()
                                    )
                                    delta[role] = float(
                                        (y.float() - ref.float()).abs().max()
                                    )
                        row = dict(
                            **job,
                            raw_us=times,
                            p50_us={k: statistics.median(v) for k, v in times.items()},
                            p95_us={
                                k: float(np.percentile(v, 95)) for k, v in times.items()
                            },
                            max_abs=delta,
                            bytes=expected * 3164160,
                            workers=cpu.workers,
                            affinity=cpu.affinity,
                            slots=128,
                            includes="installed methods, device synchronize, restored same residency outside timer; warm repeated inputs, static CPU cache and device graph; excludes full model churn",
                        )
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        del graph, output
                finally:
                    torch.npu.synchronize()
                    obj.host.clear()
                    for bank in reversed(obj.banks):
                        bank.close()
                    del obj, opt, full
                    torch.npu.empty_cache()
        finally:
            cpu.pool.shutdown()


if __name__ == "__main__":
    main()
