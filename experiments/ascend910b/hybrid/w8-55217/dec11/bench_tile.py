"""Isolated prefill packing experiment: unchanged W8 matrix, compare exact accumulators."""

import ctypes as C, json, random, statistics, sys, time, os
from pathlib import Path
import numpy as np

sys.path.insert(0, "/pkg")
from w8_store import ExpertStore

lib = C.CDLL("/tmp/paired.so")
fns = [lib.w8_grouped, lib.w8_tiled]
for fn in fns:
    fn.argtypes = [C.c_void_p] * 4 + [C.c_size_t] * 3
    fn.restype = C.c_int
rng = np.random.default_rng(1128)
clock = time.perf_counter_ns
shuffle = random.Random(1128)
cores = os.sched_getaffinity(0)
core = max(
    cores,
    key=lambda i: int(
        Path(f"/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq").read_text()
    ),
)
os.sched_setaffinity(0, {core})


def run(w, t, label):
    m, n = w.shape
    x = rng.integers(-128, 128, (t, n), dtype=np.int8)
    x[0, ::2] = -128
    x[0, 1::2] = 127
    y = np.empty((t, m), np.int32)
    ref = x.astype(np.int32) @ w.astype(np.int32).T
    sums = w.sum(1, dtype=np.int32)
    args = [v.ctypes.data for v in (x, w, sums, y)] + [n, m, t]
    samples = [[], []]
    for it in range(110):
        order = [0, 1]
        shuffle.shuffle(order)
        for k in order:
            a = clock()
            rc = fns[k](*args)
            b = clock()
            assert rc == 0 and np.array_equal(y, ref)
            if it >= 10:
                samples[k].append((b - a) / 1e3)
    return dict(
        label=label,
        shape=[t, m, n],
        raw_us=samples,
        median_us=list(map(statistics.median, samples)),
        p95_us=[np.percentile(z, 95) for z in samples],
        speedup=statistics.median(samples[0]) / statistics.median(samples[1]),
    )


store = ExpertStore("/model")
e = store.expert(0, 113)
rows = [run(rng.integers(-128, 128, (7, 96), dtype=np.int8), 5, "tail-adversarial")]
for label, w in [
    ("gate_up", np.concatenate([e[k][0] for k in ("gate_proj", "up_proj")])),
    ("down", e["down_proj"][0]),
]:
    for t in (1, 4, 8, 16, 32):
        rows.append(run(w, t, label))
print(
    json.dumps(
        dict(
            cpu=core,
            scope="single core, warm L0 E113 weights, integer projection only; no activation conversion, packing, NPU or service",
            rows=rows,
        )
    )
)
