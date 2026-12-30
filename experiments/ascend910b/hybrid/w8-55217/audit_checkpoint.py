"""Audit all W8 routed expert tensors without loading the model or tensor libraries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    root = args.checkpoint.resolve(strict=True)
    text = json.loads((root / 'config.json').read_text())['text_config']
    index = json.loads((root / 'quant_model_weights.safetensors.index.json').read_text())['weight_map']
    quant = json.loads((root / 'quant_model_description.json').read_text())
    pattern = re.compile(r'model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_offset)')
    by_shard = {}
    for key, shard in index.items():
        if found := pattern.fullmatch(key):
            by_shard.setdefault(shard, []).append((key, found.groups()))
    signatures = Counter()
    layers = Counter()
    offsets = Counter()
    for shard, entries in sorted(by_shard.items()):
        with (root / shard).open('rb') as handle:
            length, = struct.unpack('<Q', handle.read(8))
            header = json.loads(handle.read(length))
            for key, (layer, expert, proj, field) in entries:
                item = header[key]
                m, k = text['moe_intermediate_size'], text['hidden_size']
                out, width = (k, m) if proj == 'down_proj' else (m, k)
                shape, dtype = ([out, width], 'I8') if field == 'weight' else ([out, 1], 'F32')
                if item['shape'] != shape or item['dtype'] != dtype:
                    raise ValueError(f'{key}: {item}')
                assert 0 <= int(expert) < text['num_experts'] and 0 <= int(layer) < text['num_hidden_layers']
                start, end = item['data_offsets']
                size = out * (width if dtype == 'I8' else 4)
                assert end - start == size and length + 8 + end <= (root / shard).stat().st_size
                signatures[(proj, field, dtype, tuple(shape), quant.get(key), size)] += 1
                layers[int(layer)] += 1
                if field == 'weight_offset':
                    handle.seek(8 + length + start)
                    data = handle.read(size)
                    assert len(data) == size
                    offsets[proj] += sum(value != 0.0 for (value,) in struct.iter_unpack('<f', data))
    assert len(layers) == text['num_hidden_layers'] and set(layers.values()) == {text['num_experts'] * 9}
    print(json.dumps(dict(snapshot=str(root), layers=layers, nonzero_offset_values=offsets,
                          signatures=[dict(projection=p, field=f, dtype=d, shape=s, quant=q, bytes=b, tensors=n)
                                      for (p, f, d, s, q, b), n in sorted(signatures.items())]), indent=2))


if __name__ == '__main__':
    main()
