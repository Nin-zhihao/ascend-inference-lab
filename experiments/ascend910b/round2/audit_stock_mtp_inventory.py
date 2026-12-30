"""Read indexed MTP metadata and actual tensor dtypes without loading weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def inventory(name, path):
    files = [path / 'config.json', next(path.glob('*.safetensors.index.json')),
             path / 'quant_model_description.json']
    conf, index, quant = [json.loads(x.read_bytes()) for x in files]
    def is_draft(key):
        return key.startswith('mtp.') or '.mtp.' in key
    weight_map = index['weight_map']
    draft = {key: shard for key, shard in weight_map.items() if is_draft(key)}
    flags = {key: value for key, value in quant.items() if is_draft(key)}
    headers = {}
    for shard in sorted(set(draft.values())):
        with (path / shard).open('rb') as stream:
            length, = struct.unpack('<Q', stream.read(8))
            assert 0 < length <= 100_000_000
            headers[shard] = json.loads(stream.read(length))
    tensor = {key: {**headers[shard][key], 'shard': shard} for key, shard in draft.items()}
    assert tensor and tensor.keys() == flags.keys()
    return dict(quant=name, metadata_sha256={x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in files},
                architecture=conf.get('architectures'),
                config_layers={ctx: {k: v for k, v in obj.items() if 'mtp' in k or 'nextn' in k or
                                     k in {'num_hidden_layers', 'model_type'}}
                               for ctx, obj in [('root', conf), ('text_config', conf['text_config'])]},
                draft_tensors=tensor, draft_quant=flags, output_layer=weight_map.get('lm_head.weight'),
                dtype_counts=Counter(x['dtype'] for x in tensor.values()), descriptor_counts=Counter(flags.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('w4', type=Path)
    p.add_argument('w8', type=Path)
    a = p.parse_args()
    for name, path in [('w4', a.w4), ('w8', a.w8)]:
        print(json.dumps(inventory(name, path), sort_keys=True))
