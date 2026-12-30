"""Export one ARM matrix pair, preserving the measured and requested concurrency."""
import csv
import json
from pathlib import Path
import sys


def compare(base, candidate):
    if candidate['reference_run'] != base['run']:
        raise ValueError('历史来源不匹配')
    for key in ('scenario', 'first', 'tokens', 'sessions', 'server', 'follow', 'output', 'kv_mib', 'gap', 'offset'):
        if base[key] != candidate[key]:
            raise ValueError(key)
    for row in (base, candidate):
        if row['errors'] or row.get('performance_valid') is False:
            raise ValueError(row['run'])
    return {k: round((candidate[k]/base[k]-1)*100*sign, 3)
            for k,sign in [('ttft',-1),('e2e',-1),('tpot',1),('throughput',1),('overall',1)]}


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    rows = [json.loads(p.read_text(encoding='utf8')) for p in sorted(folder.glob('E3-*/summary.json')) if p.stat().st_size]
    for row in rows:
        # The original ARM launcher always used an 8 GiB SSD limit.
        row.setdefault('ssd_limit_gib', 8 if row['arm']=='GMS' else 0)
        row.setdefault('ssd_buffer_gib', 1 if row['arm']=='GMS' else 0)
    rows.sort(key=lambda r:(r['tokens'],r['follow'],r['ssd_limit_gib']))
    refs = {r['run']:r for r in rows}
    for r in rows:
        if r['arm']=='GMS':
            b = refs[r['reference_run']]
            print(r['id'], r['ssd_limit_gib'], 'GiB', 'target_seen:', b['target_seen'] and r['target_seen'], compare(b,r))
    fields = 'run ssd_limit_gib ssd_buffer_gib tokens output sessions follow target_seen running_peak stream_peak full_steps preemptions ttft ttft_p95 tpot e2e e2e_p95 throughput overall active_tps queue_ms local_compute local_cache_hit external_kv_transfer restored reuse acceptance hbm ram anon file disk_gib nvme_mib write_errors'.split()
    with (folder/'arm-matrix.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
