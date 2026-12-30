"""Extract the tune/single cold rows from the pinned layer, preserving BF16 bytes."""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(os.environ.get('STRATA_BF16_SOURCE', '/home/armuser/workspace/quantization/qwen36-35b-w4a8-20261118/source-bf16'))
IDS = range(256) if "--full-layer" in sys.argv else [130, 200, 80, 238]
SHARDS = {
    'gate_up_proj': ('model-00001-of-00026.safetensors', 'adee7bcb930aed22e0677e58d4873b48dadb1ed8001cb5c6a0487286eadb3478'),
    'down_proj': ('model-00002-of-00026.safetensors', '88f2dfd2b9e73e4b70be533dbf61bcfa3c9a0003758900fcbc9d9b96f5751d4b'),
}


def emit():
    chunks, header, offset = [], {}, 0
    for field, (name, expected) in SHARDS.items():
        with (ROOT/name).open('rb') as src:
            sha = hashlib.sha256()
            for chunk in iter(lambda: src.read(8 << 20), b''):
                sha.update(chunk)
            assert sha.hexdigest() == expected, name
            src.seek(0)
            length, = struct.unpack('<Q', src.read(8))
            key = 'model.language_model.layers.0.mlp.experts.' + field
            row = json.loads(src.read(length))[key]
            count, out_width, in_width = row['shape']
            assert count == 256 and row['dtype'] == 'BF16'
            size = 2 * out_width * in_width
            for i in IDS:
                src.seek(8 + length + row['data_offsets'][0] + i * size)
                data = src.read(size)
                assert len(data) == size
                chunks.append(data)
            end = offset + len(IDS)*size
            header[key] = {'dtype': 'BF16', 'shape': [len(IDS), out_width, in_width], 'data_offsets': [offset, end]}
            offset = end
    blob = json.dumps(header).encode()
    blob += b' ' * (-len(blob) % 8)
    sys.stdout.buffer.write(struct.pack('<Q', len(blob)) + blob)
    for chunk in chunks:
        sys.stdout.buffer.write(chunk)


if __name__ == '__main__':
    emit()
