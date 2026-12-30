"""Run W8 cold routes on CPU using the paginator's current device page table."""
from concurrent.futures import ThreadPoolExecutor

import torch

from .hot_projection_w8 import HotProjection
from .strata_cpu.cpu_executor import CpuInt8Executor
from .w8_joint_routes import finish_joint, native_hot_rows

_SHARED = None


class CombinedH1:
    def __init__(self, pager, model):
        global _SHARED
        if _SHARED is None:
            executor = CpuInt8Executor(model, budget=64 << 20, workers=4)
            _SHARED = executor, ThreadPoolExecutor(1, thread_name_prefix='strata-cold')
            print(f'STRATA_H1 workers={executor.workers} affinity={executor.affinity}', flush=True)
        self.cpu, self.dispatch = _SHARED
        self.pager = pager
        self.hot_c8 = None
        self.steps = 0

    def run(self, x, ids, weights):
        pager = self.pager
        resident = pager.es.index_select(0, ids.flatten().long()).view_as(ids)
        # Read route IDs and ownership in one transfer, on the same stream as prefill publication.
        host = torch.stack((ids, resident)).cpu()
        if host[0].min().item() < 0 or host[0].max().item() >= pager.e:
            raise ValueError('H1 requires routed expert IDs without padding')
        cold_mask = host[1] < 0
        cold = tuple(host[0][cold_mask].unique(sorted=True).tolist())
        hot_slots = host[1][~cold_mask].unique().long().to(x.device)
        pager.step.add_(1)
        pager.ages.index_copy_(0, hot_slots, pager.step.expand(hot_slots.numel()))
        if not cold:
            from .w8_paged_layer import native
            return native(x, resident, weights, pager.fields)
        cpu_x = x.detach().cpu()
        future = self.dispatch.submit(self.cpu.run, pager.layer, cpu_x, host[0], cold)
        try:
            if len(x) == 8 and hot_slots.numel():
                if self.hot_c8 is None:
                    self.hot_c8 = HotProjection(x, resident, pager.fields)
                hot_rows = self.hot_c8.run(x, resident, graph=True)
            else:
                hot_rows = native_hot_rows(x, resident, pager.fields)
        finally:
            result = future.result()
        y = finish_joint(hot_rows, (resident < 0, result.to(x.device)), ids, weights, x)
        self.steps += 1
        if pager.layer == 4 and (self.steps <= 8 or self.steps % 256 == 0):
            hot_mode = 'graph' if len(x) == 8 and hot_slots.numel() else 'compact'
            bytes_returned = result.numel() * result.element_size()
            print(f'STRATA_H1 layer={pager.layer} step={self.steps} rows={len(x)} hot={hot_mode} '
                  f'cold_routes={int(cold_mask.sum())} cold_experts={len(cold)} return_bytes={bytes_returned}',
                  flush=True)
        return y
