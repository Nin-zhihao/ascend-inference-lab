"""Exercise the frozen implementations with instrumentation at the ACL/stream boundary.
Hardware physical-row checks and graph replay are separate evidence, not simulated here.
"""

import ctypes, importlib.util, sys, types, unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


def standalone(path, deps):
    spec = importlib.util.spec_from_file_location("subject", path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(mod)
    return mod


root = Path(sys.argv.pop(1))
modroot = root / "python/sglang"
torch = MagicMock()
torch.frombuffer.return_value.reshape_as.return_value.data_ptr.return_value = 0x4000
mapped = standalone(modroot / "kernels/ops/moe/acl_mapped_rows.py", {"torch": torch})
paging = MagicMock()
ring = standalone(
    modroot / "srt/hardware_backend/npu/moe/w8_stage_ring.py",
    {
        "torch": torch,
        "sglang.kernels.ops.moe": types.SimpleNamespace(paged_experts_npu=paging),
    },
)


class TestLifecycle(unittest.TestCase):
    def alloc(self, rc=0, lookup=0, ptr=0x8800):
        calls = []
        acl = MagicMock()
        source = MagicMock()
        source.numel.return_value = 2048

        def reg(addr, size, flags):
            calls.append(("reg", size, flags))
            return rc

        def get(addr, out, flags):
            calls.append("get")
            ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = ptr
            return lookup

        acl.aclrtHostRegisterV2.side_effect = reg
        acl.aclrtHostGetDevicePointer.side_effect = get
        acl.aclrtHostUnregister.side_effect = lambda addr: calls.append("unreg") or 0
        torch.npu.synchronize.side_effect = lambda: calls.append("sync")
        return calls, acl, source

    def test_registration_and_double_close(self):
        c, a, s = self.alloc()
        with patch.object(mapped.C, "CDLL", return_value=a):
            m = mapped.MappedRows(s)
            self.assertEqual(m.address, 0x8800)
            m.close()
            m.close()
        self.assertEqual(c, [("reg", mapped.mmap.PAGESIZE, 2), "get", "sync", "unreg"])
        self.assertTrue(m.map.closed)

    def test_failed_lookup_and_register(self):
        for rc, lookup, ptr, expect in [
            (6, 0, 33, []),
            (0, 7, 0, ["get", "sync", "unreg"]),
            (0, 0, 0, ["get", "sync", "unreg"]),
        ]:
            c, a, s = self.alloc(rc, lookup, ptr)
            with (
                patch.object(mapped.C, "CDLL", return_value=a),
                self.assertRaises(RuntimeError),
            ):
                mapped.MappedRows(s)
            self.assertEqual(c[1:], expect)

    def test_failed_unregister_retains_storage(self):
        c, a, s = self.alloc()
        a.aclrtHostUnregister.side_effect = [11, 0]
        with patch.object(mapped.C, "CDLL", return_value=a):
            m = mapped.MappedRows(s)
        with self.assertRaises(RuntimeError):
            m.close()
        self.assertTrue(m.registered)
        self.assertFalse(m.map.closed)
        m.close()
        self.assertTrue(m.map.closed)

    def test_wait_before_slot_reuse_and_poison(self):
        calls = []
        ev = [MagicMock(), MagicMock()]
        stream = object()
        torch.npu.current_stream.return_value = stream
        torch.npu.Event.side_effect = ev
        for idx, e in enumerate(ev):
            e.query.return_value = False
            e.synchronize.side_effect = lambda i=idx: calls.append(("wait", i))
            e.record.side_effect = lambda s, i=idx: (
                calls.append(("record", i))
                if s is stream
                else self.fail("wrong stream")
            )
        h = [MagicMock() for _ in ring.WIDTHS]
        d = [MagicMock() for _ in ring.WIDTHS]
        for a, w in zip(h, ring.WIDTHS):
            row = a.__getitem__.return_value
            row.numel.return_value = w
            row.dtype = torch.uint8
        paging.npu_copy_storage_h2d.side_effect = lambda *a, **k: (
            calls.append("send") if k["non_blocking"] else self.fail("sync copy")
        )
        r = ring.StagedRows()
        for v in (0, 1, 2):
            r.enqueue(h, d, 0, v)
        self.assertEqual(
            calls,
            ["send"] * 6
            + [("record", 0)]
            + ["send"] * 6
            + [("record", 1), ("wait", 0)]
            + ["send"] * 6
            + [("record", 0)],
        )
        paging.npu_copy_storage_h2d.side_effect = [None, None, OSError("partial")]
        with self.assertRaises(OSError):
            r.enqueue(h, d, 0, 3)
        with self.assertRaisesRegex(RuntimeError, "discard"):
            r.enqueue(h, d, 0, 4)


if __name__ == "__main__":
    unittest.main()
