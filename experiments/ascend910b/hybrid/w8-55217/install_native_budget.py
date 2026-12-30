from pathlib import Path
p=Path('sglang/python/sglang/srt/layers/quantization/modelslim/modelslim.py');s=p.read_text();a='''        if slots:
            from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import W8PagedLayer''';b='''        if slots:
            plan = os.environ.get("STRATA_W8_SLOT_PLAN")
            if plan:
                from sglang.srt.hardware_backend.npu.moe.w8_slot_schedule import read_schedule
                caps = read_schedule(plan, os.environ.get("STRATA_W8_SLOT_PLAN_SHA256"), int(slots))
                if caps[layer.layer_id] == 256:
                    from sglang.srt.hardware_backend.npu.moe.w8_contract import validate_w8, FIELDS_W8
                    from sglang.kernels.ops.moe import paged_experts_npu as p
                    desc = {}
                    for field in FIELDS_W8:
                        t = getattr(layer, field.name)
                        desc[field.name] = dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype), format=p.get_npu_format(t), storage_bytes=p.npu_storage_nbytes(t), storage_offset=t.storage_offset())
                    # Validate actual 256-expert native tensors; no page table, host
                    # registration, or replacement of model parameters on these layers.
                    validate_w8((type(layer.w13_scheme).__name__, type(layer.w2_scheme).__name__), desc, int(slots))
                    print(f"STRATA_STORE layer={layer.layer_id} slots=256 bytes=0 backend=native_full", flush=True)
                    return
            from sglang.srt.hardware_backend.npu.moe.w8_paged_layer import W8PagedLayer''';assert s.count(a)==1;p.write_text(s.replace(a,b))
