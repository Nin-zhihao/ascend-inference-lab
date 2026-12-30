"""Build an opt-in change only for vLLM's disposable model-inspection subprocess."""
import hashlib,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:]);raw=src.read_bytes();assert hashlib.sha256(raw).hexdigest()=='a08a98aaae52ced32226aa647f58d682ac600b9572651a9b377b97846bc99212'
s=raw.decode();point='def _run() -> None:\n    # Setup plugins';assert s.count(point)==1
s=s.replace(point,'''def _run() -> None:
    if os.environ.get("STRATA_G6_INITIALIZE_INSPECTOR") == "1":
        import torch
        import torch_npu

        torch.npu.set_device(0)
        torch.empty(1, device="npu:0")
        torch.npu.synchronize()
        print("STRATA_G6_INSPECT_DEVICE", torch.npu.get_device_name(0), file=sys.stderr, flush=True)
    # Setup plugins''');dst.write_bytes(s.encode())
