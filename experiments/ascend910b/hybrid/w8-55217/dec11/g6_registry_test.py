"""Exercise the actual vLLM inspector subprocess without a cached model-info shortcut."""
import dataclasses,json,os,traceback
from pathlib import Path


def inspect_target():
    from vllm.model_executor.models.registry import _ModelInfo,_LazyRegisteredModel
    import triton
    model=_LazyRegisteredModel(module_name='vllm_ascend.models.qwen3_5_vl',class_name='AscendQwen3_5MoeForConditionalGeneration').load_model_cls()
    info=_ModelInfo.from_model_cls(model)
    return dict(architecture=model.__name__,module=model.__module__,target=str(triton.runtime.driver.active.get_current_target()),model_info=dataclasses.asdict(info))


if __name__=='__main__':
    try:
        from vllm.model_executor.models.registry import _run_in_subprocess
        result=dict(ok=True,**_run_in_subprocess(inspect_target))
    except Exception as exc:result=dict(ok=False,error=repr(exc),trace=traceback.format_exc())
    print('G6_INSPECTOR '+json.dumps(result,default=str),flush=True)
