"""Fail closed before copying a single physical expert row; contract specific to frozen Qwen W8."""
from dataclasses import dataclass
from math import prod

@dataclass(frozen=True)
class PhysicalField:
    name:str
    tail:tuple
    dtype:str
    acl_format:int
    element_bytes:int
    @property
    def row_bytes(self):return prod(self.tail)*self.element_bytes

FIELDS_W8=(PhysicalField('w13_weight',(2048,1024),'torch.int8',29,1),PhysicalField('w13_weight_scale',(1024,),'torch.bfloat16',2,2),PhysicalField('w13_weight_offset',(1024,),'torch.float32',2,4),PhysicalField('w2_weight',(512,2048),'torch.int8',29,1),PhysicalField('w2_weight_scale',(2048,),'torch.bfloat16',2,2),PhysicalField('w2_weight_offset',(2048,),'torch.float32',2,4))

def validate_w8(schemes, fields, k, e=256):
    if tuple(schemes)!=('ModelSlimW8A8Int8MoE',)*2:raise ValueError(f'Unsupported expert schemes: {schemes}')
    if e!=256 or type(k) is not int or not 0<k<e:raise ValueError('invalid Qwen W8 capacity')
    if set(fields)!={f.name for f in FIELDS_W8}:raise ValueError('invalid physical fields')
    for spec in FIELDS_W8:
        d=fields[spec.name];shape=(e,*spec.tail);stride=tuple(prod(shape[i+1:]) for i in range(len(shape)))
        if (tuple(d['shape']),tuple(d['stride']),d['dtype'],d['format'],d['storage_bytes'],d['storage_offset'])!=(shape,stride,spec.dtype,spec.acl_format,e*spec.row_bytes,0):raise ValueError(f'{spec.name}: unexpected W8 physical descriptor {d}')
    return tuple(f.row_bytes for f in FIELDS_W8)
