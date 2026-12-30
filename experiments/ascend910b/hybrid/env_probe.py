"""Run inside the target container with the target card mapped, wheel installed."""
import importlib.metadata as meta
import json
import traceback

import torch
import torch_npu


def versions():
    result = {}
    for pkg in ('torch','torch-npu','sglang','kt-kernel','triton-ascend'):
        try:
            result[pkg] = meta.version(pkg)
        except meta.PackageNotFoundError:
            result[pkg] = None
    return result


result = {'packages': versions(), 'device': torch.npu.get_device_name(0)}
try:
    import kt_kernel
    result['kt_variant'] = kt_kernel.__cpu_variant__
    result['kt_extension'] = kt_kernel.kt_kernel_ext.__file__
    from kt_kernel.utils.amx import NativeMoEWrapper, _select_rawint4_backend
    result['rawint4_group32_backend'] = _select_rawint4_backend(32).__name__
    result['kt_api'] = {name: hasattr(NativeMoEWrapper, name) for name in (
        'run_pinned_forward_sync','copy_inputs_to_cpu_buffers','submit_forward','sync_forward')}
except (ImportError, OSError, RuntimeError, AttributeError, ValueError):
    result['kt_import_error'] = traceback.format_exc()
try:
    stream = torch.npu.current_stream()
    handle = int(stream.npu_stream)
    calls = []
    owns_subscription = False
    try:
        torch_npu.npu._subscribe_report(stream)
        owns_subscription = True
    except RuntimeError as exc:
        if '107011' not in str(exc):
            raise
    torch_npu.npu._launch_host_func(stream, lambda value: calls.append(value), (handle, 17))
    stream.synchronize()
    if owns_subscription:
        torch_npu.npu._unsubscribe_report(stream)
    assert calls == [(handle, 17)], repr(calls)
    result['host_callback'] = True
except (RuntimeError, AttributeError, AssertionError, TypeError):
    result['callback_error'] = traceback.format_exc()
print(json.dumps(result,indent=2),flush=True)
