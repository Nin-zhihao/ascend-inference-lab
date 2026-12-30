from pathlib import Path
import shutil
root=Path('sglang-cpu/python/sglang');dst=root/'srt/hardware_backend/npu/moe/strata_cpu/w8_cpu_layer.py';assert not dst.exists();shutil.copyfile('w8_cpu_layer.py',dst)
f=root/'srt/layers/quantization/modelslim/modelslim.py';s=f.read_text();needle='        layer.w2_scheme.process_weights_after_loading(layer)';assert s.count(needle)==1;s=s.replace('import logging\n','import logging\nimport os\n',1).replace(needle,needle+'''
        slots = os.environ.get("STRATA_W8_CPU_SLOTS")
        if slots:
            from sglang.srt.hardware_backend.npu.moe.strata_cpu.w8_cpu_layer import W8CpuLayer
            layer._strata_cpu = W8CpuLayer(layer, int(slots))
''');f.write_text(s)
f=root/'srt/layers/moe/fused_moe_triton/layer.py';s=f.read_text();needle='        origin_hidden_states_dim = hidden_states.shape[-1]';assert s.count(needle)==1;s=s.replace(needle,'''        paged = getattr(self, "_strata_cpu", None)
        if paged is not None:
            if pre_quant_input is not None:
                raise ValueError("Strata eager W8 requires original BF16 activations")
            return paged(hidden_states, topk_output)
'''+needle);f.write_text(s)
