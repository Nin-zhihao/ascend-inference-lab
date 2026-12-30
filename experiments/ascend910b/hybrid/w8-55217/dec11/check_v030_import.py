"""Run each mode in a new Python process: avoid inherited runtime/device state."""

import sys, json, traceback

res = {"mode": sys.argv[1]}
try:
    if res["mode"] == "torch-init":
        import torch

        torch.npu.set_device(0)
        tmp = torch.zeros(1, device="npu")
        torch.npu.synchronize()
        res["torch_device"] = torch.npu.get_device_name(0)
    import triton

    res["triton_target"] = str(triton.runtime.driver.active.get_current_target())
    import vllm_ascend.models.qwen3_5_vl

    res["model_module"] = vllm_ascend.models.qwen3_5_vl.__file__
    res["ok"] = True
except Exception as exc:
    res.update(ok=False, error=repr(exc), trace=traceback.format_exc())
print("G6_IMPORT " + json.dumps(res), flush=True)
