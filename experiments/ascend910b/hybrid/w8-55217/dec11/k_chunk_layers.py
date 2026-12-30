"""Cold-cache preflight: route-chunk sizes on the same actual 910B layer and inputs."""

import hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import torch
from k_split_oracle import fields, ROOT
from k_prefill_replay import hot_slots
from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_cpu_layer import (
    W8CpuLayer,
    native,
)
from sglang.srt.hardware_backend.npu.moe.strata_cpu.cpu_executor import CpuInt8Executor


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    fixtures = ROOT / "k-prefill-base.Gkm0el"
    sig = json.loads((fixtures / "fixture-sha.json").read_bytes())["files"]
    ranks = json.loads((ROOT / "causal-cold-routes.json").read_bytes())["rankings"]
    cpu = CpuInt8Executor("/model")
    try:
        with (
            ThreadPoolExecutor(1) as dispatch,
            Path("/results/cases.jsonl").open("x") as out,
        ):
            for lid in (0, 10, 20, 30, 39):
                f = fixtures / f"prefill-l{lid:02}.pt"
                assert hashlib.sha256(f.read_bytes()).hexdigest() == sig[f.name]
                t = torch.load(f, weights_only=True)
                x, ii, ww = [t[k].npu() for k in ("x", "ids", "weights")]
                ii = ii.int()
                full = fields(lid)
                ref = native(x, ii, ww, full)
                assert torch.equal(ref.cpu(), t["output"])
                hot = ranks[str(lid)][:128]
                obj = W8CpuLayer.__new__(W8CpuLayer)
                obj.hot = set(hot)
                obj.layer = lid
                obj.calls = 0
                obj.cpu = cpu
                obj.dispatch = dispatch
                obj.fields = hot_slots(full, hot)
                obj.table = torch.tensor(
                    [hot.index(e) if e in hot else -1 for e in range(256)],
                    device="npu",
                    dtype=torch.int32,
                )
                del full
                for chunk in (32, 128, 256) if lid % 20 == 0 else (256, 128, 32):
                    cpu.packs.clear()
                    cpu.bytes = 0
                    cpu.peak = 0
                    obj.route_chunk = chunk
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    y = obj(x, SimpleNamespace(topk_ids=ii, topk_weights=ww))
                    torch.npu.synchronize()
                    seconds = time.perf_counter() - start
                    same = torch.equal(y, ref)
                    row = dict(
                        layer=lid,
                        chunk=chunk,
                        seconds=seconds,
                        peak_packed=cpu.peak,
                        equal=same,
                        max_abs=(y.float() - ref.float()).abs().max().item(),
                    )
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    assert same, row
                del obj, ref, x, ii, ww, y
                torch.npu.empty_cache()
    finally:
        cpu.pool.shutdown()


if __name__ == "__main__":
    main()
