"""Freeze baseline storage contract or compare a candidate without pointer dependence."""
import argparse
import hashlib
import json
import pathlib


def contract(record):
    assert record['runner'].startswith('vllm_ascend.worker.v2.')
    assert record['budget_bytes'] == 8 * 1024**3
    actual = record['actual_unique_storage_bytes']
    assert 0 < actual <= record['budget_bytes']
    assert actual == sum(item['bytes'] for item in record['storages'])
    assert len(record['groups']) == 4
    assert sum(len(group['layers']) for group in record['groups']) == 40
    return {key: record[key] for key in (
        'budget_bytes', 'actual_unique_storage_bytes', 'num_blocks', 'groups',
        'cache_dtype', 'mamba_cache_dtype', 'mamba_ssm_cache_dtype', 'planned_tensors'
    )} | {'unique_storage_sizes': sorted(item['bytes'] for item in record['storages']),
         'named_views': [{k: view[k] for k in ('name', 'shape', 'stride', 'dtype', 'storage_id', 'storage_offset')}
                         for view in record['views']]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('record', type=pathlib.Path)
    parser.add_argument('--frozen', type=pathlib.Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    data = args.record.read_bytes()
    values = json.loads(data)['results']
    assert len(values) == 1
    result = contract(values[0])
    if args.freeze:
        assert not args.frozen.exists()
        args.frozen.write_text(json.dumps({'source_sha256': hashlib.sha256(data).hexdigest(), 'contract': result}, indent=2), encoding='utf-8')
    else:
        expected = json.loads(args.frozen.read_bytes())['contract']
        assert result == expected, 'Candidate KV layout differs from frozen B0; stop before E4/E5'
    print(json.dumps({'passed': True, 'freeze': args.freeze,
                      'actual_unique_bytes': result['actual_unique_storage_bytes'],
                      'blocks': result['num_blocks']}))
