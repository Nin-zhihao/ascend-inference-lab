from pathlib import Path
import shutil
root=Path('sglang-hybrid/python/sglang');f=root/'srt/layers/quantization/modelslim/modelslim.py';s=f.read_text();src='''        slots = os.environ.get("STRATA_W8_PAGED_SLOTS")''';assert s.count(src)==1;s=s.replace(src,'''        h_slots = os.environ.get("STRATA_W8_HYBRID_SLOTS")
        if h_slots:
            if os.environ.get("STRATA_W8_PAGED_SLOTS") or os.environ.get("STRATA_W8_CPU_SLOTS"):
                raise ValueError("A single W8 engine mode must be selected")
            from sglang.srt.hardware_backend.npu.moe.w8_hybrid_layer import W8HybridLayer
            layer._strata_paged = W8HybridLayer(layer,int(h_slots))
            return
'''+src);f.write_text(s);shutil.copyfile('w8_hybrid_layer.py',root/'srt/hardware_backend/npu/moe/w8_hybrid_layer.py')
