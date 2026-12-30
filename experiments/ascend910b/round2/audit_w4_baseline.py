"""Recompute stock W4 C1/C8 and cross-quantization diagnostic deltas."""
import argparse
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import summarize


def read(path):
    return json.loads(path.read_bytes())


def cell(raw, count):
    rows = [json.loads(line) for line in raw.splitlines()]
    assert sorted(row['sequence'] for row in rows) == list(range(count))
    output = summarize(rows, 1024, 32)
    assert output['valid'] == count
    return output


def public_launch(manifest):
    cmd = list(manifest['command'])
    cmd[2] = '<checkpoint>'
    cmd[cmd.index('--worker-extension-cls') + 1] = '<observer>'
    env = {k: v for k, v in manifest['env'].items() if k != 'PYTHONPATH'}
    return cmd, env


def audit(root, w8_archive):
    launch = read(root / 'launch.json')
    actual = read(root / 'actual-weights-kv.json')
    assert read(root / 'native.json')['passed'] and read(root / 'production-restored.json')['passed']
    assert actual['w4_layers'] == 40
    cells = []
    with tarfile.open(w8_archive, 'r:gz') as w8:
        orig = 'e3-b0-original-201'
        before = json.load(w8.extractfile(orig + '-launch.json'))
        assert public_launch(launch) == public_launch(before)
        for n in (1, 8):
            for domain in ('same-domain', 'mixed-domain'):
                data = root / f'c{n}-{domain}'
                result = cell((data / 'requests.jsonl').read_bytes(), n)
                assert result == read(data / 'summary.json')
                entry = dict(concurrency=n, domain=domain, w4=result)
                if n == 8:
                    key = f'{orig}-{domain}-cold-diagnostic'
                    proto = json.load(w8.extractfile(key + '/manifest.json'))
                    this_proto = read(data / 'manifest.json')
                    assert all(proto[k] == this_proto[k] for k in ('input_sha256', 'script_sha256'))
                    entry['w8_historical'] = cell(w8.extractfile(key + '/requests.jsonl').read(), n)
                    entry['output_throughput_delta_fraction'] = (result['output_tokens_s']
                                                                / entry['w8_historical']['output_tokens_s'] - 1)
                cells.append(entry)
    return dict(cells=cells, w4_native_slots=actual['w4_layers'], w4_weight_storage_bytes=actual['npu_weight_storage_bytes'],
                w4_actual_unique_kv_bytes=actual['kv']['actual_unique_storage_bytes'],
                cross_quantization_only=True, paired_same_window=False, formal_acceptance=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence', type=Path)
    p.add_argument('original_w8_archive', type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.evidence, args.original_w8_archive), indent=2))
