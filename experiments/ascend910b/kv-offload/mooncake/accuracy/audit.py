"""Reject unverifiable paths before comparing any output."""
import re

CPU = '0-7,12-31'
SOURCES = ('local_cache_hit', 'external_kv_transfer', 'local_compute')


def namespace(run, role, key, attempt, mode):
    return f'{run}:{role}:{key}:{attempt}:{mode}'


def audit(row, sample, expected, salt):
    if row.get('cache_namespace') != salt or row.get('path') != expected:
        return 'INVALID', 'namespace/path'
    for k in (*SOURCES, 'ssd_ops', 'ssd_read_bytes', 'load_errors', 'mapping_errors', 'cross_reads'):
        if type(row.get(k)) is not int or row[k] < 0:
            return 'INVALID', k
    if row['load_errors'] or row['mapping_errors'] or row['cross_reads']:
        return 'FAIL', 'cache error'
    n = len(sample['prompt_token_ids'])
    if (row['prompt_tokens'] != n or sum(row[k] for k in SOURCES) != n or row['local_cache_hit']
            or not row['request_id'] or not row['batch_verified'] or not row['affinity_verified']):
        return 'INVALID', 'source/affinity'
    if (expected != 'gm') != bool(row['external_kv_transfer']):
        return 'INVALID', 'external_kv_transfer'
    if expected == 'ssd' and not (row['ssd_ops'] and row['ssd_read_bytes']):
        return 'INVALID', 'SSD evidence missing'
    if expected != 'ssd' and row['ssd_ops']:
        return 'INVALID', 'unexpected SSD read'
    if expected == 'memory' and row['ssd_read_bytes']:
        return 'INVALID', 'ambiguous memory path'
    return 'PASS', ''


def attribute(log, rows, delta):
    # Prefix cache reset and unique salts imply zero local hits. Verify before attribution.
    if delta['local_cache_hit'] != 0:
        raise ValueError('local cache hit')
    for r in rows:
        loads = set(map(int, re.findall(re.escape(r['request_id']) + r'[^\n]*need to load: (\d+)', log)))
        if len(loads) > 1:
            raise ValueError('ambiguous lookup')
        ext = loads.pop() if loads else 0
        r.update(local_cache_hit=0, external_kv_transfer=ext, local_compute=r['prompt_tokens'] - ext)
    return all(sum(r[k] for r in rows) == delta[k] for k in SOURCES)
