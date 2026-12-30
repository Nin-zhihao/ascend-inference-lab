"""Pair H0/H1/H2 with native ordered finalize on frozen real layer-zero traces."""

import hashlib, json, random, statistics, time
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch_npu  # register NPU device
from service_cost_replay import layer_for
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    root = Path("/probe")
    p = root / "costs.rPn7yt/plan"
    rank_file = p / "ranks.json"
    assert (
        hashlib.sha256(rank_file.read_bytes()).hexdigest()
        == "a9b49ce0d99056bfcad68c0d45d71c1bc188744d6e76cb2da26c5ae16552d0e7"
    )
    plan = p / "schedule.json"
    assert (
        hashlib.sha256(plan.read_bytes()).hexdigest()
        == "fbf77df041599fee8281ecef93a031e70196ce7054354abc69fb837e5ee683da"
    )
    jobs = [
        r
        for r in json.loads(plan.read_bytes())["measure"]
        if r["layer"] == 0 and r["split"] == "tune"
    ]
    assert len(jobs) == 6
    hot = json.loads(rank_file.read_bytes())["rankings"]["0"]
    cpu = CpuInt8Executor("/model")
    rng = random.Random(897)
    modes = ["H0", "H1", "H2"]
    try:
        with (
            ThreadPoolExecutor(1) as pool,
            Path("/results/pairs.jsonl").open("x") as out,
        ):
            layer, restore = layer_for(0, hot, cpu, pool)
            layer.policy = "H"
            layer.joint = True
            for job in jobs:
                f = root / "route-fixtures-base.aybRML" / job["file"]
                assert hashlib.sha256(f.read_bytes()).hexdigest() == job["fixture_sha"]
                t = torch.load(f, weights_only=True)
                ids = t["ids"].int()
                mask = ~torch.isin(ids, torch.tensor(hot[:128]))
                assert mask.sum().item() == job["cold_routes"]
                x = t["x"].npu()
                top = SimpleNamespace(
                    topk_ids=ids.npu(), topk_weights=t["weights"].npu()
                )
                expected = t["output"].npu()
                raw = {m: [] for m in modes}
                for i in range(110):
                    rng.shuffle(modes)
                    ys = {}
                    for m in modes:
                        restore()
                        layer.return_mode = m
                        torch.npu.synchronize()
                        start = time.perf_counter_ns()
                        ys[m] = layer(x, top)
                        torch.npu.synchronize()
                        us = (time.perf_counter_ns() - start) / 1000
                        if i >= 10:
                            raw[m].append(us)
                    assert (
                        torch.equal(ys["H0"], ys["H1"])
                        and torch.equal(ys["H1"], ys["H2"])
                        and torch.allclose(ys["H1"], expected, atol=0.01, rtol=0.01)
                    )
                cold = int(mask.sum())
                row = dict(
                    **job,
                    timing_us=raw,
                    p50_us={k: statistics.median(v) for k, v in raw.items()},
                    p95_us={k: float(np.percentile(v, 95)) for k, v in raw.items()},
                    expected_return_bytes=dict(
                        H0=ids.numel() * x.shape[1] * 4,
                        H1=ids.numel() * x.shape[1] * 4,
                        H2=cold * (4 + x.shape[1] * 4),
                    ),
                    scope="eager, equal arithmetic/placement, four pinned P workers; per-route FP32, sparse positions INT32. Predicted return bytes exclude runtime overhead. Whole-model G1 independent.",
                )
                out.write(json.dumps(row) + "\n")
                out.flush()
            from calibrated_h3_screen import screen
            from joint_h_timeline import capture
            import traceback

            # Preserve independently valid samples if a later comparison or its
            # trace parser fails. A device/runtime error must still abort the run.
            failures = {}
            try:
                with Path('/results/h3-pairs.jsonl').open('x', buffering=1) as h3out:
                    screen(layer, restore, jobs, root, h3out)
            except AssertionError:
                failures['h3'] = traceback.format_exc()
            for c in (8, 16):
                job = next(j for j in jobs if j['rows'] == c)
                f = root/'route-fixtures-base.aybRML'/job['file']
                assert hashlib.sha256(f.read_bytes()).hexdigest() == job['fixture_sha']
                t = torch.load(f, weights_only=True)
                top = SimpleNamespace(topk_ids=t['ids'].int().npu(), topk_weights=t['weights'].npu())
                try:
                    capture(layer, restore, job, t['x'].npu(), top, t['output'].npu(), Path('/results'))
                except AssertionError:
                    failures[f'timeline_c{c}'] = traceback.format_exc()
            if failures:
                Path('/results/screen-failures.json').write_text(json.dumps(failures, indent=2))
                raise RuntimeError('Incomplete H comparisons: ' + ', '.join(failures))
    finally:
        cpu.pool.shutdown()


if __name__ == "__main__":
    main()
