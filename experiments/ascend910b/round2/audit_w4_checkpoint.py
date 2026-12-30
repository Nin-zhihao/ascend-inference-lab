"""Audit ModelSlim v3 export against the independently sealed BF16 files."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct


def load(path):
    return json.loads(path.read_bytes())


def digest(path, offset=0, count=None):
    h = hashlib.sha256()
    with path.open('rb') as f:
        f.seek(offset)
        while count is None or count > 0:
            block = f.read(8 << 20 if count is None else min(count, 8 << 20))
            if not block:
                assert count is None, path
                break
            h.update(block)
            if count is not None:
                count -= len(block)
    return h.hexdigest()


def indexed(root, name):
    index = load(root / name)['weight_map']
    out = {}
    files = sorted(set(index.values()))
    for name in files:
        assert Path(name).name == name, name
        path = root / name
        with path.open('rb') as f:
            size = struct.unpack('<Q', f.read(8))[0]
            assert 0 < size < 100_000_000
            header = json.loads(f.read(size))
        header.pop('__metadata__', None)
        offset = 0
        for key, item in sorted(header.items(), key=lambda kv: kv[1]['data_offsets'][0]):
            lo, hi = item['data_offsets']
            assert lo == offset and hi >= lo and index[key] == name and key not in out, key
            offset = hi
            out[key] = (path, 8 + size + lo, hi - lo, item['dtype'], item['shape'])
        assert path.stat().st_size == 8 + size + offset, path
    assert out.keys() == index.keys()
    return out, files


def audit(run):
    source, output = run / 'source-bf16', run / 'output-v3'
    old, old_files = indexed(source, 'model.safetensors.index.json')
    new, new_files = indexed(output, 'quant_model_weights.safetensors.index.json')
    desc = load(output / 'quant_model_description.json')
    config = load(output / 'config.json')
    assert not config.get('quantization_config') and desc['group_size'] == 0 and desc['version'] == '1.0.0'
    assert config['text_config'] == load(source / 'config.json')['text_config']
    assert (len(old_files), len(new_files)) == (26, 6)
    expected = set()
    formats = Counter()
    for layer in range(40):
        for expert in range(256):
            for proj in ('gate_proj', 'up_proj', 'down_proj'):
                down = proj == 'down_proj'
                out_ch, in_ch = (2048, 512) if down else (512, 2048)
                prefix = 'model.language_model.layers.{}.mlp.experts.{}.{}'.format(layer, expert, proj)
                for field, dtype, shape in [('weight', 'I8', [out_ch // 2, in_ch]),
                                            ('weight_scale', 'F32', [out_ch, 1]),
                                            ('weight_offset', 'F32', [out_ch, 1]),
                                            ('scale_bias', 'F32', [out_ch, 16 if down else 1])]:
                    key = prefix + '.' + field
                    expected.add(key)
                    actual_dtype, actual_shape = new[key][3:]
                    assert desc[key] == 'W4A8_DYNAMIC' and (actual_dtype, actual_shape) == (dtype, shape), (key, actual_dtype, actual_shape)
                    formats[(proj, field, dtype, tuple(shape))] += 1
    assert expected == {k for k, v in desc.items() if v == 'W4A8_DYNAMIC'}
    unchanged, differences, intentional_w8, renamed = Counter(), [], [], []
    for name, (path, offset, length, dtype, shape) in old.items():
        if re.fullmatch(r'model\.language_model\.layers\.\d+\.mlp\.experts\.(down_proj|gate_up_proj)', name):
            continue
        if name.startswith('mtp.') and '.mlp.experts.' in name:
            assert dtype == 'BF16' and shape[0] == 256
            row = length // 256
            stem, projection = name.rsplit('.', 1)
            for e in range(256):
                names = ('down_proj',) if projection == 'down_proj' else ('gate_proj', 'up_proj')
                for i, proj in enumerate(names):
                    k = '{}.{}.{}.weight'.format(stem, e, proj)
                    chunk = row // len(names)
                    p, o, n, d, s = new[k]
                    assert desc[k] == 'FLOAT' and d == dtype and n == chunk, k
                    assert digest(p, o, n) == digest(path, offset + e * row + i * chunk, chunk), k
                    unchanged['mtp_split_BF16'] += 1
            continue
        if desc.get(name) == 'W8A8_DYNAMIC':
            assert '.self_attn.' in name and not name.startswith('mtp.') and not name.endswith('.o_proj.weight'), name
            assert new[name][3] == 'I8' and new[name][4] == shape, name
            assert all(desc.get(name[:-6] + suffix) == 'W8A8_DYNAMIC' for suffix in ('weight_scale', 'weight_offset')), name
            intentional_w8.append(name)
            continue
        if name not in new:
            renamed.append(name)
            continue
        p, o, n, d, s = new[name]
        if (n, d, s) != (length, dtype, shape) or digest(p, o, n) != digest(path, offset, length):
            differences.append(dict(name=name, source=[dtype, shape], output=[d, s]))
        else:
            kind = 'vision' if 'visual.' in name else ('mtp' if name.startswith('mtp.') else 'target_non_routed')
            unchanged[kind] += 1
    shard_sha256 = {name: digest(output / name) for name in new_files}
    source_verified = load(run / 'source-inventory.json')['sha256']
    remote_index = {entry['Path']: entry['Sha256'] for entry in load(run / 'modelscope-files.json')['Data']['Files'] if entry.get('Sha256')}
    assert all(source_verified[n] == remote_index[n] for n in old_files + ['config.json', 'model.safetensors.index.json'])
    recipe = digest(run / 'experimental-w4a8.yaml')
    assert recipe == (run / 'recipe.sha256').read_text().split()[0]
    calib = Path('/home/armuser/workspace/quantization/qwen38-w4a8-20261014/.venv/lib/python3.12/site-packages/msmodelslim/lab_calib/calibImages')
    calib_hashes = {p.name: digest(p) for p in sorted(calib.glob('*.jpg'))}
    assert len(calib_hashes) == 2
    return dict(shard_sha256=shard_sha256, shard_bytes=sum((output / n).stat().st_size for n in new_files),
                output_metadata_sha256={p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name not in new_files},
                source_inventory_sha256=digest(run / 'source-inventory.json'), source_shard_sha256=source_verified,
                recipe_sha256=recipe, calib_sha256=calib_hashes, quantization_labels=Counter(v for k, v in desc.items() if k in new),
                format_rows=[list(k) + [v] for k, v in sorted(formats.items())],
                non_expert_unchanged=unchanged, intentional_attention_w8=intentional_w8,
                missing_same_name=renamed, unexpected_changes=differences,
                quantizer='msmodelslim 26.1.0', quantizer_image=(run / 'quant-image.txt').read_text().strip())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.run), indent=2))
