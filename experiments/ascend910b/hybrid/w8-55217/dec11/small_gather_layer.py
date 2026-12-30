"""Compare six-field H2D vs gather for the production low-diversity prefill branch."""

import json, random, statistics, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from handoff_device_probe import layer
from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import native
from sglang.kernels.ops.moe import paged_experts_npu as pg


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    obj, full = layer(0)
    obj.bulk_prefill = False
    obj.gather_prefill = True
    obj.ring = None
    obj.keep_prefill = True
    try:
        path = Path("/probe/k-prefill-base.Gkm0el/prefill-l00.pt")
        t = torch.load(path, weights_only=True)
        x = t["x"][:32].npu()
        w = t["weights"][:32].npu()
        dx = x[:8].contiguous()
        di = t["ids"][:8].int().npu()
        dw = w[:8].contiguous()
        dt = SimpleNamespace(topk_ids=di, topk_weights=dw)
        dec_ref = native(dx, di, dw, full)
        obj.gather_small_prefill = False
        obj(dx, dt)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            dy = obj(dx, dt)
        ptrs = lambda: [
            v.data_ptr()
            for v in (
                obj.se,
                obj.es,
                obj.ages,
                obj.step,
                obj.src,
                obj.dst,
                obj.cnt,
                obj.hosts,
                obj.slots,
                obj.widths,
            )
        ]
        fixed = ptrs()
        rng = random.Random(113)
        with Path("/results/rows.jsonl").open("x") as out:
            for unique in (16, 64, 128):
                # Each token has top-8 distinct routes; repeat across tokens; expert order is non-contiguous.
                dom = random.Random(321).sample(range(256), unique)
                ids = torch.tensor(
                    [dom[i % unique] for i in range(256)],
                    dtype=torch.int32,
                    device="npu",
                ).view(32, 8)
                tk = SimpleNamespace(topk_ids=ids, topk_weights=w)
                ref = native(x, ids, w, full)
                times = [[], []]
                for i in range(110):
                    arms = [0, 1]
                    rng.shuffle(arms)
                    for a in arms:
                        obj.gather_small_prefill = bool(a)
                        torch.npu.synchronize()
                        start = time.perf_counter_ns()
                        y = obj(x, tk)
                        torch.npu.synchronize()
                        dt_us = (time.perf_counter_ns() - start) / 1000
                        assert torch.equal(y, ref) and ptrs() == fixed
                        if i >= 10:
                            times[a].append(dt_us)
                        if i in (0, 109):
                            assert obj.se.cpu().tolist() == dom + [-1] * (128 - unique)
                            assert [obj.es[e].item() for e in dom] == list(
                                range(unique)
                            )
                            for bank, field in zip(obj.banks, obj.fields):
                                width = pg.npu_row_nbytes(field)
                                h = torch.empty(
                                    (128, width), dtype=torch.uint8, pin_memory=True
                                )
                                pg.npu_copy_storage_d2h(h, field)
                                assert torch.equal(h[:unique], bank.tensor[dom])
                            graph.replay()
                            torch.npu.synchronize()
                            assert torch.equal(dy, dec_ref) and ptrs() == fixed
                row = dict(
                    unique=unique,
                    route_rows=32,
                    routes=256,
                    bytes=unique * 3164160,
                    per_arm_samples=100,
                    p50_us=list(map(statistics.median, times)),
                    p95_us=[np.percentile(v, 95) for v in times],
                    raw_us=times,
                    graph_handoff_exact=True,
                    physical_fields=6,
                    scope="controlled routes, frozen real activations, host entry through native GMM and publication; no service claim",
                )
                out.write(json.dumps(row) + "\n")
                out.flush()
    finally:
        obj.host.clear()
        torch.npu.synchronize()
        for bank in reversed(obj.banks):
            bank.close()


if __name__ == "__main__":
    main()
