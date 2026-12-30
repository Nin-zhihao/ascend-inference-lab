"""Audit serial recovery against Mooncake counters, cold recompute and stock IDs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from check_split_focus import compare, rows


def ssd_snapshots(log):
    # Two clients report interleaved counters. Only the reader reports batch_get.
    active = False
    seen = False
    for line in log.splitlines():
        if 'batch_get_into_multi_buffers:' in line:
            active = True
        found = re.search(r'SSD Read: (.*?), ops=(\d+)', line)
        if found:
            timestamp = datetime.fromisoformat(line[:26]).replace(tzinfo=timezone.utc).timestamp()
            if active or not seen:
                yield timestamp, found[1], int(found[2])
            seen = seen or active
            active = False


def check_log(folder, prefix, count):
    log = (folder/f'{prefix}-server.log').read_text(encoding='utf-8-sig')
    assert 'GMS_ALIGN_APPLIED' in log and '9ad6a4732a05beb7bcb07a331a4908fefe597dce9eb2deb1dff8480188da07c7' in log
    assert 'SPLIT_TRACE' not in log and log.count('POST /v1/completions HTTP/1.1" 200 OK') == count
    assert 'ACL graph replay is active' in log and 'num_spec_tokens=2' in log
    assert 'reset_prefix_cache?reset_external=false' in log
    assert not any(s in log for s in ('BUFFER_OVERFLOW', 'KV load failed', 'Failed to load blocks',
                                      'SSD read failed', 'Failed to put', 'ERROR', 'Traceback'))
    return log


def check_totals(folder, prefix, requests):
    totals = (folder/f'{prefix}-metrics.txt').read_text(encoding='utf-8-sig')
    assert re.search(r'num_preemptions_total\{[^}]+\} 0\.0', totals)
    for name in requests[0]['metrics']:
        observed = next(line for line in totals.splitlines() if name in line)
        assert sum(r['metrics'][name] for r in requests) == float(observed.split()[-1]), name


def verify(folder):
    log = check_log(folder, 'offload', 13)
    snapshots = list(ssd_snapshots(log))
    data = rows(folder/'offload-requests.jsonl')
    requests = [r for r in data if r['label'] != 'cool']
    assert len(requests) == len(set(r['request'] for r in requests)) == 13
    assert all(a['end'] < b['begin'] for a, b in zip(requests, requests[1:]))
    assert len(set(r['salt'] for r in requests if r['label'] != 'restore')) == 11
    check_totals(folder, 'offload', requests)
    for r in requests:
        m = r['metrics']
        assert not m['local_cache_hit'] and m['local_compute'] + m['external_kv_transfer'] == r['prompt']
        assert (m['external_kv_transfer'] > 0) == (r['label'] == 'restore')
    native = {r['k']: r for r in rows(folder/'native-focus.jsonl') if r['label'] == 'fresh1'}
    results = {}
    for k, idx, steps in [(64, 24, [10]), (16, 32, [11, 15, 25])]:
        prime, restore, fresh = [r for r in requests if (r['k'], r['sample']) == (k, idx)]
        assert [r['label'] for r in (prime, restore, fresh)] == ['prime', 'restore', 'fresh']
        assert prime['salt'] == restore['salt'] != fresh['salt'] and restore['digest'] == fresh['digest']
        assert native[k]['sample'] == idx and native[k]['metrics']['local_compute'] == 1024*k
        for row in (restore, fresh):
            assert row['retrieval'] and len(row['ids']) == len(row['top']) == 32
            assert row['metrics']['num_drafts'] > 0 and all(len(t) == 10 for t in row['top'])
        external = restore['metrics']['external_kv_transfer']
        assert any(restore['request'] in line and f'need to load: {external}' in line for line in log.splitlines())
        # Include the reporting lag, but never the next request.
        before = max(s for s in snapshots if s[0] < restore['begin'])
        after = max(s for s in snapshots if restore['end'] < s[0] < fresh['begin'])
        results[k] = dict(sample=idx, external=external, computed=restore['metrics']['local_compute'],
                          ssd_ops=after[2]-before[2], ssd_total=[before[1], after[1]],
                          read_bytes=restore['read_bytes'], vs_native=compare(restore, native[k]),
                          vs_recompute=compare(restore, fresh), tokens={s: restore['ids'][s-1] for s in steps})
    return results


def verify_batch(folder):
    log = check_log(folder, 'offload-c8', 24)
    data = rows(folder/'offload-c8.jsonl')
    totals = {r['label']: r for r in data if r['label'].endswith('-totals')}
    check_totals(folder, 'offload-c8', list(totals.values()))
    phases = {}
    for phase in ('prime', 'restore', 'fresh'):
        group = {r['sample']: r for r in data if r['label'] == phase}
        assert set(group) == set(range(24, 32))
        m = totals[phase+'-totals']['metrics']
        assert not m['local_cache_hit'] and m['num_drafts'] > 0
        assert m['local_compute'] + m['external_kv_transfer'] == sum(r['prompt'] for r in group.values())
        assert (m['external_kv_transfer'] > 0) == (phase == 'restore')
        phases[phase] = group
    assert len({r['request'] for group in phases.values() for r in group.values()}) == 24
    assert len({r['salt'] for phase in ('prime', 'fresh') for r in phases[phase].values()}) == 16
    samples = {}
    for idx, r in phases['restore'].items():
        f = phases['fresh'][idx]
        assert r['digest'] == f['digest'] and r['salt'] == phases['prime'][idx]['salt'] != f['salt']
        assert all(len(row['ids']) == len(row['top']) == 32 for row in (r, f))
        loads = re.findall(re.escape(r['request']) + r'[^\n]*need to load: (\d+)', log)
        # A waiting request can be looked up repeatedly before it is scheduled.
        assert len(set(loads)) == 1, (idx, loads)
        samples[idx] = dict(external=int(loads[0]), retrieval=[r['retrieval'], f['retrieval']],
                            **compare(r, f))
    assert sum(s['external'] for s in samples.values()) == totals['restore-totals']['metrics']['external_kv_transfer']
    serial = next(r for r in rows(folder/'offload-requests.jsonl') if r['label']=='restore' and r['k']==64)
    snapshots = list(ssd_snapshots(log))
    start = min(r['begin'] for r in phases['restore'].values())
    end = max(r['end'] for r in phases['restore'].values())
    cold = min(r['begin'] for r in phases['fresh'].values())
    before = max(s for s in snapshots if s[0] < start)
    after = max(s for s in snapshots if end < s[0] < cold)
    return dict(samples=samples, ssd_ops=after[2]-before[2], ssd_total=[before[1], after[1]],
                sample24_vs_serial={p: compare(phases[p][24], serial) for p in ('restore','fresh')},
                totals=totals)


def verify_isolation(folder):
    batch = rows(folder/'offload-c8.jsonl')
    pair = {r['label']: r for r in batch if r.get('sample') == 24}
    _, restore, fresh = rows(folder/'offload-isolate.jsonl')
    serial = next(r for r in rows(folder/'offload-requests.jsonl') if r['label']=='fresh' and r['k']==64)
    assert pair['prime']['salt'] == pair['restore']['salt'] == restore['salt']
    assert fresh['salt'] not in {r.get('salt') for r in batch} and fresh['metrics']['local_compute'] == 65536
    assert restore['metrics']['external_kv_transfer'] == 64512 and restore['metrics']['local_compute'] == 1024
    for row in (restore, fresh):
        assert row['retrieval'] and row['digest'] == serial['digest'] == pair['restore']['digest']
        assert row['metrics']['local_cache_hit'] == 0 and len(row['top']) == 32
    check_totals(folder, 'offload-isolate', [r for r in batch if 'metrics' in r] + [restore, fresh])
    log = (folder/'offload-isolate-server.log').read_text(encoding='utf-8-sig')
    assert restore['request'] in log and log.count('POST /v1/completions HTTP/1.1" 200 OK') == 2
    snapshots = list(ssd_snapshots(log))
    before = max(s for s in snapshots if s[0] < restore['begin'])
    after = max(s for s in snapshots if restore['end'] < s[0] < fresh['begin'])
    return dict(ssd_ops=after[2]-before[2], vs_recompute=compare(restore, fresh),
                vs_batch_restore=compare(restore, pair['restore']), fresh_vs_serial=compare(fresh, serial),
                step10={k:r['ids'][9] for k,r in [('batch_restore',pair['restore']), ('batch_fresh',pair['fresh']),
                                                   ('isolated_restore',restore), ('isolated_fresh',fresh)]})


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions must be enabled')
    if sys.argv[2:] in (['batch'], ['isolate']):
        audit = verify_batch if sys.argv[2] == 'batch' else verify_isolation
        print(json.dumps(audit(Path(sys.argv[1])), indent=2))
        raise SystemExit(0)
    report = verify(Path(sys.argv[1]))
    print(json.dumps(report, indent=2))
    for sample in report.values():
        assert sample['vs_recompute']['identical_top10'] == 32
        assert sample['vs_recompute']['first_difference'] is None
        assert sample['vs_native']['first_difference'] is None
        assert sample['ssd_ops'] > 0
