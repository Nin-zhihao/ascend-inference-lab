"""Measure pinned H2D submission, elapsed DMA stream time and completion."""
import argparse
import csv
import os
import statistics
import sys
import time


def measure(torch, size, depth, transfers, trials):
    host = [torch.full((size,), i, dtype=torch.uint8, pin_memory=True) for i in range(depth)]
    device = [torch.empty_like(buf, device="npu") for buf in host]
    stream = torch.npu.Stream()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    samples = []
    for trial in range(trials + 1):
        submitted = 0.0
        begin = time.perf_counter()
        with torch.npu.stream(stream):
            start.record(stream)
            for offset in range(0, transfers, depth):
                queue_start = time.perf_counter()
                for i in range(min(depth, transfers - offset)):
                    device[i].copy_(host[i], non_blocking=True)
                submitted += time.perf_counter() - queue_start
                # Depth one is a host-synchronous control; other depths fence
                # only the end of the bounded window.
                stream.synchronize()
            end.record(stream)
        end.synchronize()
        elapsed = time.perf_counter() - begin
        if trial:
            samples.append((submitted, start.elapsed_time(end) / 1000, elapsed))
    for i in range(depth):
        if not torch.equal(device[i].cpu(), host[i]):
            raise RuntimeError(f"H2D byte mismatch in slot {i}")
    submit, stream_elapsed, wall = (statistics.median(x) for x in zip(*samples))
    return dict(bytes_per_copy=size, queue_depth=depth, copies=transfers, trial_count=trials,
                submitted_s=submit, stream_window_s=stream_elapsed, wall_s=wall,
                gib_per_second=size * transfers / (1024**3 * wall),
                affinity=" ".join(map(str, sorted(os.sched_getaffinity(0)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--transfers", type=int, default=64)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if args.trials < 1 or args.transfers < 8:
        parser.error("need at least one measured trial and eight transfers")
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(args.device)
    writer = None
    for exponent in range(18, 26):
        for depth in (1, 2, 4, 8):
            row = measure(torch, 2**exponent, depth, args.transfers, args.trials)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
