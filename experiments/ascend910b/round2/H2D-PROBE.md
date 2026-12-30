# 910B H2D and compute overlap — 2026-11-18

Host arm-lab, 910B4-1/arch2201, PCI `0000:03:00.0`, CANN 9.2.1,
driver 26.0.rc1, image/hash in `host-preflight.json`. The device and all 32
available CPUs were on `node0`. Local placement is recorded in
`probe-status.json`; remote NUMA is not applicable on this host.

`h2d.csv`: 8 sizes (256 KiB to 32 MiB), 4 queue depths (1, 2, 4, 8), 64
copies per trial, one warm-up and five measured trials. All written buffers
passed a full D2H comparison. Depth 1 fences each pinned nonblocking copy
from the host; depths 2/4/8 fence each bounded window. This is a comparison
of synchronous vs queued **wait policy** on the same pinned API. It is not
a measurement of the model's pageable `acl.rt.memcpy` path. `submitted_s`
measures enqueue calls; `stream_window_s` includes host gaps between fences.

| Copy size | Depth 1 GiB/s | Depth 8 GiB/s |
|---:|---:|---:|
| 256 KiB | 4.20 | 12.02 |
| 512 KiB | 7.66 | 16.39 |
| 1 MiB | 11.21 | 19.16 |
| 32 MiB | 22.18 | 23.51 |

`overlap-summary.jsonl`: seven trials, median. Eight independent pinned
transfers totaling 64 MiB and eight BF16 4096×4096 GEMMs took 7.291 ms on
one stream and 4.793 ms on two streams (34.3% less wall time). Median host
submission was 0.414 vs 0.399 ms; completion wait was 6.851 vs 4.380 ms.
Separate copy-only and GEMM-only samples were 2.823 and 4.646 ms.

`overlap-raw.tar.gz` contains the independent profiled iteration. The device
`task_time.csv` has eight `MEMCPY_ASYNC` intervals (stream 45, 2.629140 ms
cumulative) and eight MatMulV3 intervals (stream 44, 4.444680 ms cumulative).
The sum of their interval intersections is 2.226680 ms. These buffers are
independent; this establishes hardware overlap potential and does not
establish correct consume/reuse lifetimes or the same gain for routed MoE.

Source: `h2d_probe.py` and `overlap_probe.py`. Production health, original
model, sealed configuration and ten shard hashes were checked after the
first H2D window in `production-restored-verify-round2-demand-01.json`.
