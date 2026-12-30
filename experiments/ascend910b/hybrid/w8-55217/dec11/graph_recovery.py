"""Frozen 6,400-slot image: recover captured decode after an interrupted eager prefill.
Use a real paged layer with K=128 (the service uses mixed layer capacities).
"""

import hashlib, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from handoff_device_probe import layer, native, paging
from sglang.srt.hardware_backend.npu.moe import w8_paged_layer as impl


class InterruptedCopy(Exception):
    pass


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    root = Path("/probe")
    placement = json.loads((root / "host-budget.2nejYv/plan.json").read_bytes())
    lid = 20
    assert placement['slots'][lid] == 128
    obj, full = layer(lid)
    obj.bulk_prefill = False
    obj.gather_prefill = True
    obj.keep_prefill = True
    obj.ring = None
    # Use fixed model-scale activations and 16*8 distinct routes at the capacity boundary.
    f = root / f"k-prefill-base.Gkm0el/prefill-l{lid:02}.pt"
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == json.loads((root / "k-prefill-base.Gkm0el/fixture-sha.json").read_bytes())[
            "files"
        ][f.name]
    )
    t = torch.load(f, weights_only=True)
    dev = "npu:0"
    x = t["x"][:16].npu()
    ids = torch.arange(128, device=dev, dtype=torch.int32).reshape(16, 8)
    weights = t["weights"][:16].npu()
    top = SimpleNamespace(topk_ids=ids, topk_weights=weights)
    expected = native(x, ids, weights, full)
    base_ids = ids.clone()
    prefx = t["x"][:32].npu()
    prefids = (
        (torch.arange(256, device=dev, dtype=torch.int32) + 128)
        .remainder(256)
        .reshape(32, 8)
    )
    pw = t["weights"][:32].npu()
    pt = SimpleNamespace(topk_ids=prefids, topk_weights=pw)
    pref_ref = native(prefx, prefids, pw, full)

    records = []

    def pointers():
        return [
            v.data_ptr()
            for v in [
                obj.se,
                obj.es,
                obj.ages,
                obj.step,
                obj.cnt,
                obj.src,
                obj.dst,
                *obj.fields,
            ]
        ]

    def check(label, want, miss):
        torch.npu.synchronize()
        assert torch.equal(out, want)
        assert obj.cnt.item() == miss and fixed == pointers()
        owners = obj.se.cpu().tolist()
        reverse = obj.es.cpu().tolist()
        assert len(set(owners)) == 128 and all(
            e >= 0 and reverse[e] == s for s, e in enumerate(owners)
        )
        checked = 0
        for table, host in zip(obj.fields, obj.host):
            w = paging.npu_row_nbytes(table)
            buf = torch.empty((128, w), dtype=torch.uint8, pin_memory=True)
            paging.npu_copy_storage_d2h(buf, table)
            assert torch.equal(buf, host[owners])
            checked += buf.numel()
        records.append(
            dict(
                case=label,
                misses=miss,
                physical_bytes=checked,
                equal_native=True,
                fixed_addresses=True,
            )
        )

    try:
        obj(x, top)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out = obj(x, top)
        fixed = pointers()
        graph.replay()
        check("boundary-all-hit", expected, 0)
        counter = []

        def fail(hosts, slots, widths, src, dst, count, *, layout):
            # Actual DMA over three frozen fields, using the live source/destination plan.
            experts = src[: count.item()].cpu().tolist()
            victims = dst[: len(experts)].cpu().tolist()
            for table, bank in zip(obj.fields[:3], obj.host[:3]):
                for e, v in zip(experts, victims):
                    paging.npu_copy_storage_h2d(
                        table,
                        bank[e : e + 1],
                        slot_offset=v,
                        num_rows=1,
                        non_blocking=True,
                    )
            torch.npu.synchronize()
            counter.append(len(experts))
            raise InterruptedCopy()

        with patch.object(impl, "compact_page_in", fail):
            try:
                obj(prefx, pt)
            except InterruptedCopy:
                pass
            else:
                raise AssertionError("partial prefill unexpectedly returned")
        assert (
            counter == [128]
            and (obj.se == -1).all()
            and (obj.es == -1).all()
            and fixed == pointers()
        )
        graph.replay()
        check("recover-after-three-fields", expected, 128)
        assert torch.equal(obj(prefx, pt), pref_ref)
        graph.replay()
        check("successful-overflow-then-replay", expected, 128)
        ids.copy_(base_ids[:1].expand_as(base_ids))
        repeat = native(x, ids, weights, full)
        graph.replay()
        check("repeated-hot-after-recovery", repeat, 0)
        Path("/results/result.json").write_text(
            json.dumps(
                dict(
                    layer=lid,
                    fixture_sha=hashlib.sha256(f.read_bytes()).hexdigest(),
                    partial_copy_fields=3,
                    partial_copy_experts=counter[0],
                    checks=records,
                    scope="Injected between submitted fields in eager prefill; ACL default hardware stream and real transfers, simulated application error, no hardware reset. Next graph uses same addresses.",
                ),
                indent=2,
            )
        )
    finally:
        torch.npu.synchronize()
        obj.host.clear()
        for bank in reversed(obj.banks):
            bank.close()


if __name__ == "__main__":
    main()
