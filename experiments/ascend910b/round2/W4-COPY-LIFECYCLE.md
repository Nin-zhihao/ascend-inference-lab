# W4 fallback copy staging — 910B attempt 235

This diagnostic used the real packed fields from output-v3 layer 0, a
full-size 256-index buffer, and the same fixed set of 210 requested IDs
(37 contiguous runs) for each copy policy. The routing set is constructed
for reproducibility; it is not a serving trace. Each policy had one warm-up
and six measured repetitions. Diff checks compare the addressed slices in
all six fields to stock physical bytes. No change was made to serving defaults.

| Path | Bytes | Submissions | Median elapsed | Extra pinned |
|---|---:|---:|---:|---:|
| Pageable synchronous, exact | 338,042,880 | 222 | 17.76 ms | 0 |
| Pageable synchronous, coalesce small fields | 339,738,624 | 78 | 17.32 ms | 0 |
| Pinned asynchronous, exact | 338,042,880 | 259 | 91.02 ms | 8 MiB |
| Pinned asynchronous, coalesce small fields | 339,738,624 | 115 | 81.01 ms | 8 MiB |

Bank capacity was 4 MiB; larger runs were split. Coalescing covers only the
four fields with rows of 4–16 KiB. The exact pinned path spent about
66.87 ms copying into staging, 13.03 ms submitting entries and recording
events, 2.71 ms waiting for bank reuse, and 0.011 ms at the final ready
fence (component medians; they need not sum). Pageable calls are blocking;
their elapsed numbers include movement and are not pure submission time.

The lifecycle subtest used an actual NPU consumer and a separate copy stream.
The consumer saw the old bytes before overwrite; reads after ready saw the
new bytes. A failure and a cancellation after the first real async H2D
drained in-flight transfers without returning a ready ticket. Subsequent
staging reuse and device readback passed. Error injection is confined to
the diagnostic process, and did not provoke a hardware fault.

Retain exact synchronous demand. This bounded pinned ring did not beat the
existing path. The pageable coalesced case cuts calls, but 2.5% in one
isolated transfer workload is insufficient evidence of a model-level gain.
No async policy was enabled in serving, and the result does not test the
grouped ready/cold compute overlap of task 3.5.

Implementation: `w4_copy_queue_probe.py`. Raw timings and lifecycle
records: `w4-copy-235-raw.tar.gz`, `w4-copy-235.json`.
