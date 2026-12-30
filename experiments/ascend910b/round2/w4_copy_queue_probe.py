"""Test bounded pinned staging and copy/compute ordering with real W4 fields."""
import statistics
import time

import torch


class CancelledCopy(RuntimeError):
    pass


class Queue:
    """An isolated candidate: callers may publish only after transfer returns."""

    def __init__(self, bank_bytes=4 << 20):
        self.buffers = [torch.empty(bank_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.bank_bytes = bank_bytes
        self.stream = torch.npu.Stream()

    def copy(self, jobs, *, consumed, submit=None, cancelled=lambda: False):
        import acl

        submit = submit or acl.rt.memcpy_async
        events = [None, None]
        copies = moved = reuse_ns = staging_ns = submit_ns = 0
        start = time.perf_counter_ns()
        try:
            # Record ownership outside this helper only after the ready fence.
            with torch.npu.stream(self.stream):
                self.stream.wait_event(consumed)
                for addr, data in jobs:
                    for offset in range(0, data.numel(), self.bank_bytes):
                        if cancelled():
                            raise CancelledCopy('cancelled before enqueue')
                        src = data[offset:offset + self.bank_bytes]
                        bank = copies % 2
                        t = time.perf_counter_ns()
                        if events[bank] is not None:
                            events[bank].synchronize()
                        reuse_ns += time.perf_counter_ns() - t
                        t = time.perf_counter_ns()
                        target = self.buffers[bank][:src.numel()]
                        target.copy_(src)
                        staging_ns += time.perf_counter_ns() - t
                        t = time.perf_counter_ns()
                        code = submit(addr + offset, src.numel(), target.data_ptr(), src.numel(), 1,
                                      self.stream.npu_stream)
                        if code:
                            raise RuntimeError(f'ACL async copy failed: {code}')
                        events[bank] = self.stream.record_event()
                        submit_ns += time.perf_counter_ns() - t
                        moved += src.numel()
                        copies += 1
                ready = self.stream.record_event()
            t = time.perf_counter_ns()
            ready.synchronize()
            ready_wait_ns = time.perf_counter_ns() - t
            if cancelled():
                raise CancelledCopy('cancelled before publication')
        except BaseException:
            # A partially completed or cancelled batch cannot publish. Drain
            # already enqueued work before any owner may reuse staging.
            self.stream.synchronize()
            raise
        return dict(bytes=moved, calls=copies, bank_reuse_wait_ns=reuse_ns, staging_ns=staging_ns,
                    submit_ns=submit_ns, ready_wait_ns=ready_wait_ns, wall_ns=time.perf_counter_ns() - start)


def _jobs(store, target, runs, coalesce):
    for name, layout in store.layouts.items():
        dst = getattr(target, name).untyped_storage().data_ptr()
        field_runs = [(0, 256)] if coalesce and layout.row_bytes <= 16384 else runs
        for start, end in field_runs:
            yield dst + start * layout.row_bytes, store.buffers[name][start:end].flatten()


def check_lifetime(queue):
    import acl

    # Consume the old bytes and record completion on an independent stream.
    size = 1 << 20
    old = torch.full((size,), 9, dtype=torch.uint8, device='npu')
    consumed_value = torch.empty_like(old)
    new = torch.full((size,), 33, dtype=torch.uint8)
    consumed_value.copy_(old)
    done = torch.npu.current_stream().record_event()
    dst = old.untyped_storage().data_ptr()
    queue.copy([(dst, new)], consumed=done)
    assert bool((consumed_value == 9).all()) and torch.equal(old.cpu(), new)

    def aborted(cancel):
        calls = []
        def submit(*args):
            calls.append(1)
            return 17 if len(calls) > 1 else acl.rt.memcpy_async(*args)
        kwargs = (dict(submit=submit, cancelled=lambda: bool(calls)) if cancel else dict(submit=submit))
        try:
            queue.copy([(dst, new), (dst, new)], consumed=done, **kwargs)
        except CancelledCopy:
            assert cancel and len(calls) == 1
        except RuntimeError as exc:
            assert not cancel and str(exc) == 'ACL async copy failed: 17' and len(calls) == 2
        else:
            raise AssertionError('aborted ticket was returned')
        queue.copy([(dst, new)], consumed=done)
        assert torch.equal(old.cpu(), new)

    aborted(False)
    aborted(True)
    return dict(old_consumer_observed_old_bytes=True, read_after_ready_exact=True,
                failure_while_in_flight_no_ticket=True, cancellation_while_in_flight_no_ticket=True,
                staging_reuse_after_failure_and_cancel=True)


def measure(store, target, full, raw):
    from vllm_ascend.expert_offload.fallback import fallback_runs

    queue = Queue()
    checks = check_lifetime(queue)
    trials = {}
    requested = [i for i in range(256) if (i * 37) % 256 < 210]
    runs = fallback_runs(requested, set(), 256)
    for case in ('pageable_sync_exact', 'pageable_coalesced_small', 'pinned_exact', 'pinned_coalesced_small'):
        rows = []
        for attempt in range(7):
            if case == 'pageable_sync_exact':
                t = time.perf_counter_ns()
                moved, calls = store.copy_runs(target, runs)
                row = dict(bytes=moved, calls=calls, wall_ns=time.perf_counter_ns() - t)
            elif case == 'pageable_coalesced_small':
                from vllm_ascend.expert_offload.storage import acl_copy
                t = time.perf_counter_ns()
                torch.npu.current_stream().synchronize()
                moved = calls = 0
                for addr, data in _jobs(store, target, runs, True):
                    acl_copy(addr, data.data_ptr(), data.numel(), 1)
                    moved += data.numel()
                    calls += 1
                row = dict(bytes=moved, calls=calls, wall_ns=time.perf_counter_ns() - t)
            else:
                done = torch.npu.current_stream().record_event()
                row = queue.copy(_jobs(store, target, runs, case == 'pinned_coalesced_small'), consumed=done)
            if attempt:
                rows.append(row)
        for field, layout in store.layouts.items():
            src = raw(getattr(full, field))
            dst = raw(getattr(target, field))
            size = layout.row_bytes
            for a, b in ([(0, 256)] if case.endswith('coalesced_small') and size <= 16384 else runs):
                assert torch.equal(src[a * size:b * size], dst[a * size:b * size]), (case, field, a, b)
        trials[case] = dict(samples=rows, median={k: statistics.median(row[k] for row in rows) for k in rows[0]})
    return dict(cases=trials, checks=checks, requested_experts=requested, contiguous_runs=len(runs),
                extra_pinned_bytes=2 * queue.bank_bytes, real_checkpoint_fields=True,
                shape='single synthetic sparse fallback request, no model overlap claim')
