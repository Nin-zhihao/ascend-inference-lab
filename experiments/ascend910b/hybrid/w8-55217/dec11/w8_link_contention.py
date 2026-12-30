"""Diagnostic: CPU streaming reads vs six raw physical W8 H2D/D2H fields on 910B.
Uses disjoint, pre-touched buffers; does not estimate file IO or per-miss latency.
"""

import argparse, concurrent.futures, hashlib, json, random, resource, threading, time
from pathlib import Path
import numpy as np
import torch
import paged_experts_npu as pg

FIELDS = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_offset",
    "w2_weight_offset",
)
WIDTHS = (2097152, 1048576, 2048, 4096, 4096, 8192)
now = time.perf_counter_ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("store", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    rows = 16
    src = []
    dst = []
    dev = []
    hashes = {}
    for field, width in zip(FIELDS, WIDTHS):
        path = args.store / f"0-{field}.nzrow"
        assert path.stat().st_size == 256 * width
        with path.open("rb") as f:
            raw = f.read(rows * width)
        hashes[field] = hashlib.sha256(raw).hexdigest()
        h = torch.empty((rows, width), dtype=torch.uint8, pin_memory=True)
        h.numpy()[:] = np.frombuffer(raw, dtype=np.uint8).reshape(rows, width)
        src.append(h)
        dst.append(torch.empty_like(h, pin_memory=True))
        dev.append(torch.empty(h.shape, dtype=h.dtype, device="npu:0"))
    assert all(x.is_pinned() for x in src + dst)
    payload = rows * sum(WIDTHS)
    assert payload == 50626560
    # Disjoint 256 MiB host stream; 4 independent workers, each one read/reduction.
    a = np.arange(32 * 1024 * 1024, dtype=np.uint64)
    chunks = np.array_split(a, 4)
    expected = int(a.sum(dtype=np.uint64))
    assert expected > 0
    stream = torch.npu.current_stream()
    pool = concurrent.futures.ThreadPoolExecutor(4)

    def read_chunk(chunk, barrier):
        barrier.wait()
        start = now()
        total = int(np.add.reduce(chunk, dtype=np.uint64))
        return start, now(), total

    def run(direction, cpu):
        barrier = threading.Barrier(5) if cpu else None
        futures = [pool.submit(read_chunk, c, barrier) for c in chunks] if cpu else []
        if cpu:
            barrier.wait()
        begin = now()
        if direction == "h2d":
            for d, h in zip(dev, src):
                pg.npu_copy_storage_h2d(d, h, num_rows=rows, non_blocking=True)
        elif direction == "d2h":
            for d, h in zip(dev, dst):
                pg.npu_copy_storage_d2h(h, d)
        submitted = now()
        stream.synchronize()
        complete = now()
        jobs = [f.result() for f in futures]
        assert not cpu or sum(v[2] for v in jobs) == expected
        cs = min((v[0] for v in jobs), default=0)
        ce = max((v[1] for v in jobs), default=0)
        return dict(
            transfer_ns=complete - begin if direction else None,
            submit_ns=submitted - begin if direction else None,
            wait_ns=complete - submitted if direction else None,
            cpu_ns=ce - cs if cpu else None,
            overlap_host_ns=max(0, min(complete, ce) - max(begin, cs))
            if cpu and direction
            else None,
        )

    try:
        run("h2d", False)
        run("d2h", False)
        assert all(torch.equal(x, y) for x, y in zip(src, dst))
        order = [
            ("h2d", False),
            ("d2h", False),
            ("", True),
            ("h2d", True),
            ("d2h", True),
        ]
        rnd = random.Random(1001)
        raw_rows = []
        for i in range(110):
            rnd.shuffle(order)
            for direction, cpu in order:
                obs = run(direction, cpu)
                if i >= 10:
                    raw_rows.append(
                        dict(rep=i - 10, direction=direction, cpu=cpu, **obs)
                    )
        assert all(torch.equal(x, y) for x, y in zip(src, dst))
        stats = {}
        for direction, cpu in order:
            obs = [
                r for r in raw_rows if r["direction"] == direction and r["cpu"] == cpu
            ]
            assert len(obs) == 100
            stats[str((direction, cpu))] = {}
            for key in (
                "transfer_ns",
                "submit_ns",
                "wait_ns",
                "cpu_ns",
                "overlap_host_ns",
            ):
                values = [r[key] for r in obs if r[key] is not None]
                if values:
                    stats[str((direction, cpu))][key] = dict(
                        p50=float(np.median(values)),
                        p95=float(np.percentile(values, 95)),
                    )
            v = stats[str((direction, cpu))]
            if direction:
                v["payload_GB_s_at_p50"] = payload / v["transfer_ns"]["p50"]
            if cpu:
                v["cpu_read_GB_s_at_p50"] = a.nbytes / v["cpu_ns"]["p50"]
        args.out.write_text(
            json.dumps(
                dict(
                    rows=rows,
                    field_widths=WIDTHS,
                    source_hashes=hashes,
                    transfer_bytes=payload,
                    cpu_bytes=a.nbytes,
                    raw=raw_rows,
                    stats=stats,
                    maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    scope="sustained diagnostic. H2D async, D2H sync; host overlap is not DMA-engine overlap. CPU uses uint64 sum, not expert GEMM.",
                )
            )
        )
    finally:
        pool.shutdown()


if __name__ == "__main__":
    main()
