"""Fixed-size hot projections for calibrated H1, keeping CPU dispatch and final merge outside ACL Graph."""
import time
import torch
from .w8_paged_layer import native


class HotProjection:
    def __init__(self, x, slot, fields):
        self.fields = fields
        self.x = torch.empty_like(x)
        self.slots = torch.empty_like(slot)
        self.route_rows = torch.arange(slot.numel(),device=x.device) // slot.shape[1]
        self.ones = torch.ones((slot.numel(),1),dtype=x.dtype,device=x.device)
        self.graph = None
        self.replays = 0
        self.capture_ms = None

    def project(self):
        rows = self.x.index_select(0,self.route_rows)
        # Each cold row executes a dummy slot-0 projection; finish_joint replaces
        # its value with the CPU result before any route weight is applied.
        slots = self.slots.clamp_min(0).reshape(-1,1)
        return native(rows,slots,self.ones,self.fields)

    def run(self, x, slot, graph):
        self.x.copy_(x); self.slots.copy_(slot)
        if not graph:
            return self.project()
        if self.graph is None:
            begin=time.perf_counter_ns()
            self.project(); torch.npu.synchronize()
            captured=torch.npu.NPUGraph()
            with torch.npu.graph(captured):
                self.output=self.project()
            self.graph=captured
            torch.npu.synchronize();self.capture_ms=(time.perf_counter_ns()-begin)/1e6
        self.graph.replay();self.replays+=1
        return self.output
