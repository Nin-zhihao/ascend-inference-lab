from pathlib import Path
import shutil
root=Path('sglang/python/sglang/srt/hardware_backend/npu/moe');f=root/'w8_paged_layer.py';s=f.read_text();ref='        fields=[getattr(layer,f).detach() for f in FIELDS];self.e=fields[0].shape[0];widths=[p.npu_row_nbytes(f) for f in fields];self.bytes=sum(widths)';assert s.count(ref)==1
s=s.replace(ref,'''        from .w8_contract import validate_w8
        fields=[getattr(layer,f).detach() for f in FIELDS];self.e=fields[0].shape[0]
        if any(getattr(layer,name,None) is not None for name in ('w13_scale_bias','w2_scale_bias')):raise ValueError('W4 scale bias is not a W8 field')
        desc={name:dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),format=p.get_npu_format(t),storage_bytes=p.npu_storage_nbytes(t),storage_offset=t.storage_offset()) for name,t in zip(FIELDS,fields)}
        widths=list(validate_w8((type(layer.w13_scheme).__name__,type(layer.w2_scheme).__name__),desc,k));self.bytes=sum(widths)''');f.write_text(s);shutil.copyfile('w8_contract.py',root/'w8_contract.py')
