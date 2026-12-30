"""Exercise the immutable eager service callable with real six-field W8 rows."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from sglang.kernels.ops.moe import paged_experts_npu as paging
from sglang.kernels.ops.moe.eager_slots_w8 import EagerSlots
from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import FIELDS, W8PagedLayer, native, staging

EXPERTS = [1, 2, 3, 7]
STORE = Path("/store")
COPY = paging.npu_copy_storage_h2d


def make_layer(record):
    layer = W8PagedLayer.__new__(W8PagedLayer)
    layer.layer = record["layer"]
    layer.e, layer.k, layer.bytes = 256, 2, 3164160
    layer.ctl, layer.calls = EagerSlots(layer.k), 0
    layer.host, layer.fields = [], []
    reference = []
    for field in FIELDS:
        spec = record["fields"][field]
        dtype = getattr(torch, spec["dtype"].split(".")[-1])
        def allocate(n):
            shape = (n, *spec["shape"][1:])
            if spec["format"] == 29:
                return paging.npu_alloc_opaque_slot_table(shape, dtype, torch.device("npu:0"), 29)
            return torch.empty(shape, dtype=dtype, device="npu:0")
        file = STORE / f"{layer.layer}-{field}.nzrow"
        assert file.stat().st_size == spec["storage_bytes"]
        host = torch.from_file(str(file), size=file.stat().st_size, dtype=torch.uint8).reshape(256, -1)
        full = allocate(len(EXPERTS))
        for index, expert in enumerate(EXPERTS):
            row = host[expert]
            buf = staging()[:row.numel()]
            buf.copy_(row)
            COPY(full, buf.view(1, -1), slot_offset=index, num_rows=1)
        reference.append(full)
        layer.fields.append(allocate(layer.k))
        layer.host.append(host)
    return layer, reference


def execute(layer, reference, x, ids, case, expected_transfers, fault_after=None):
    raw = torch.tensor(ids, dtype=torch.int32)
    weights = torch.full(raw.shape, 0.25, dtype=torch.float32)
    weights[:, 0] = 0.75
    topk = SimpleNamespace(topk_ids=raw.npu(), topk_weights=weights.npu())
    positions = raw.clone()
    for i, expert in enumerate(EXPERTS):
        positions[raw == expert] = i
    expected = native(x, positions.npu(), topk.topk_weights, reference)
    fields = {id(t): i for i, t in enumerate(layer.fields)}
    writes = []
    owner = list(layer.ctl.owners)
    def checked_copy(dst, src, *, slot_offset, num_rows):
        if fault_after is not None and len(writes) == fault_after:
            raise OSError("injected partial W8 transfer")
        j = fields[id(dst)]
        assert j == len(writes) % 6 and num_rows == 1
        matches = [e for e in EXPERTS if torch.equal(layer.host[j][e], src[0])]
        if j == 0:
            assert len(matches) == 1
            owner[slot_offset] = matches[0]
        assert owner[slot_offset] in matches
        COPY(dst, src, slot_offset=slot_offset, num_rows=1)
        writes.append((slot_offset, j))
    with patch.object(paging, "npu_copy_storage_h2d", checked_copy):
        try:
            actual = layer(x, topk)
        except OSError as exc:
            assert str(exc) == "injected partial W8 transfer" and len(writes) == fault_after
            torch.npu.synchronize()
            assert layer.ctl.poisoned
            return dict(layer=layer.layer, case=case, writes=len(writes), failed_before_output=True)
    assert fault_after is None and len(writes) == 6 * expected_transfers
    assert torch.equal(actual, expected), (layer.layer, case, (actual-expected).abs().max())
    for j, field in enumerate(layer.fields):
        buf = torch.empty((layer.k, paging.npu_row_nbytes(field)), dtype=torch.uint8, pin_memory=True)
        paging.npu_copy_storage_d2h(buf, field)
        for slot, expert in enumerate(owner):
            if expert is not None:
                assert torch.equal(buf[slot], layer.host[j][expert])
    return dict(layer=layer.layer, case=case, writes=len(writes), owners=owner, exact_output=True, physical_fields=6)


def main():
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    file = Path("/probe/b0-eager-w8-statefix.vxbUdO/experts-228.jsonl")
    specs = {r["layer"]:r for r in map(json.loads, file.read_text().splitlines())}
    a, b = [make_layer(specs[i]) for i in (0, 10)]
    x = torch.randn((2, 2048), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(416)).npu()
    def check(obj, ids, name, writes, fail=None):
        print(json.dumps(execute(*obj, x, ids, name, writes, fail)), flush=True)
    dup = [[1,2],[2,1]]
    check(a, dup, "cold load and repeated routes", 2)
    check(a, dup, "all hit", 0)
    old = a[0].ctl.acquire([1,2], lambda *_: None, lambda: None)
    check(a, [[1,3],[3,1]], "single miss", 1)
    try:
        a[0].ctl.validate(old)
    except RuntimeError as exc:
        assert "stale" in str(exc)
    else:
        raise AssertionError("evicted lease reused")
    check(b, dup, "independent second layer", 2)
    check(a, [[1,3],[3,1]], "return to first layer", 0)
    check(a, [[1,2],[3,7]], "four experts in two slots", 4)
    check(b, [[1,7],[7,1]], "partial copy on occupied victim", 1, 3)
    try:
        b[0].ctl.validate({})
    except RuntimeError as exc:
        assert "discard" in str(exc)
    else:
        raise AssertionError("accepted poisoned slots")
    check(make_layer(specs[10]), dup, "fresh executor after failure", 2)


if __name__ == "__main__":
    main()
