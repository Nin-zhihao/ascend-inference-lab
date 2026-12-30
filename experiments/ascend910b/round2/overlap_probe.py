"""Compare independent pinned DMA and GEMM on one and two NPU streams."""
import argparse
import json
from pathlib import Path
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace', type=Path)
    args = p.parse_args()
    import torch
    import torch_npu

    torch.npu.set_device(0)
    copy_stream, gemm_stream = torch.npu.Stream(), torch.npu.Stream()
    size, queue, iterations = 8 << 20, 8, 8
    host = [torch.full((size,), i + 11, dtype=torch.uint8, pin_memory=True) for i in range(queue)]
    dest = [torch.empty((size,), dtype=torch.uint8, device='npu') for _ in host]
    left = torch.ones((4096, 4096), dtype=torch.bfloat16, device='npu')
    right = torch.ones_like(left)
    output = torch.empty_like(left)
    torch.npu.synchronize()

    def event():
        return torch.npu.Event(enable_timing=True)

    def measure(mode):
        compute = copy_stream if mode == 'serial' else gemm_stream
        start, dma_end, gemm_end = event(), event(), event()
        begin = time.perf_counter()
        start.record(copy_stream)
        if compute is not copy_stream:
            compute.wait_event(start)
        submit_begin = time.perf_counter()
        if mode != 'gemm_only':
            with torch.npu.stream(copy_stream):
                for src, dst in zip(host, dest):
                    dst.copy_(src, non_blocking=True)
                dma_end.record(copy_stream)
        if mode != 'copy_only':
            with torch.npu.stream(compute):
                for _ in range(iterations):
                    torch.mm(left, right, out=output)
                gemm_end.record(compute)
        submitted = time.perf_counter() - submit_begin
        if mode != 'gemm_only':
            dma_end.synchronize()
        if mode != 'copy_only':
            gemm_end.synchronize()
        wall = time.perf_counter() - begin
        return dict(wall_s=wall, submit_s=submitted, wait_s=(time.perf_counter() - submit_begin) - submitted,
                    copy_done_ms=0 if mode == 'gemm_only' else start.elapsed_time(dma_end),
                    gemm_done_ms=0 if mode == 'copy_only' else start.elapsed_time(gemm_end))

    data = {}
    for mode in ('copy_only', 'gemm_only', 'serial', 'overlap'):
        measure(mode)
        trials = [measure(mode) for _ in range(7)]
        data[mode] = {k: statistics.median(t[k] for t in trials) for k in trials[0]}
    assert all(torch.equal(a, b.cpu()) for a, b in zip(host, dest))
    assert float(output[0, 0].cpu()) == 4096
    print(json.dumps(dict(bytes_per_copy=size, queued_bytes=queue * size, gemm_count=iterations,
                          dtype='bf16', trials=7, samples=data)), flush=True)
    if args.trace:
        torch.npu.synchronize()
        cls = torch_npu.profiler.ProfilerActivity
        with torch_npu.profiler.profile(activities=[cls.CPU, cls.NPU],
                                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(args.trace))):
            with torch.profiler.record_function('strata::independent_h2d_gemm'):
                measure('overlap')


if __name__ == '__main__':
    main()
