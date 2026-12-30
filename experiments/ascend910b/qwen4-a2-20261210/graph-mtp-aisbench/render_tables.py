"""Render the Markdown coverage and comparison tables from measured rounds."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


SIZES = {1024: (1, 4, 8), 8192: (1, 4, 8), 16384: (1, 4), 32768: (1, 2), 65536: (1, 2), 131072: (1,)}
MODES = ('A', 'B', 'C')


def metric(rows, field):
    return median(float(row[field]) for row in rows)


def cell(rows):
    if not rows:
        return '待采集'
    values = [float(row['output_tok_s']) for row in rows]
    return f'{median(values):.2f} [{min(values):.2f}, {max(values):.2f}] · {len(rows)}/3 轮'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--audit', type=Path)
    args = parser.parse_args()
    verified = None
    if args.audit:
        verified = {(row['mode'], row['input_tokens'], row['concurrency'], row['repeat'])
                    for row in json.loads(args.audit.read_text()) if row['mode_verified']}
    groups = defaultdict(list)
    with args.summary.open(newline='', encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            length, concurrency = int(row['input_tokens']), int(row['concurrency'])
            if verified is None or (row['mode'], length, concurrency, row['repeat']) in verified:
                groups[length, concurrency, row['mode']].append(row)
    tables = [
        '## Graph + MTP3 输出吞吐与覆盖', '',
        '吞吐单位为 token/s，各格为轮次中位数 [最小值, 最大值]。', '',
        '| 输入 token | 并发 | Target Decode 图尺寸（token） | 输出吞吐 |',
        '|---:|---:|---|---:|',
    ]
    for size, levels in SIZES.items():
        for level in levels:
            shapes = list(range(4, 4 * level + 1, 4))
            tables.append(f'| {size:,} | {level} | `{shapes}` | {cell(groups.get((size, level, "C"), []))} |')
    tables += ['', '## 延迟、MTP 与资源', '',
               '延迟列为各轮 P95 的中位数，单位 ms。逐轮 mean/P50/P95/P99 和吞吐见 CSV。输出固定 1,024 token。', '',
               '| 输入 token | 并发 | 模式 | 成功数 | TTFT P95 | TPOT P95 | ITL P95 | E2E P95 | HBM 峰值 MiB | KV 采样峰值 | Preemption | MTP 接受率 |',
               '|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (size, level, mode), rows in sorted(groups.items()):
        if mode != 'C':
            continue
        success = sum(int(row['success']) for row in rows)
        latencies = [f'{metric(rows, name + "_p95_ms"):.2f}' for name in ('ttft', 'tpot', 'itl', 'e2e')]
        hbm = max((int(row['hbm_peak_mib']) for row in rows if row['hbm_peak_mib']), default='—')
        kv = max((float(row['kv_peak_fraction']) for row in rows if row.get('kv_peak_fraction')), default=None)
        peak_kv = f'{kv:.1%}' if kv is not None else '—'
        preemptions = sum(int(float(row['preemptions'])) for row in rows)
        drafted = sum(float(row['draft_tokens']) for row in rows)
        accepted = sum(float(row['accepted']) for row in rows)
        rate = f'{accepted / drafted:.2%}' if drafted else '—'
        tables.append('| ' + ' | '.join(map(str, (f'{size:,}', level, mode, success, *latencies, hbm, peak_kv, preemptions, rate))) + ' |')
    args.output.write_text('\n'.join(tables) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
