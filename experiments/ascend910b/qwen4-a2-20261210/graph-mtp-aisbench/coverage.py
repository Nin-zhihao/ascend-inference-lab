"""Join planned cases with verified round results and orchestration status."""

import argparse
import csv
import json
from pathlib import Path

from render_tables import MODES, SIZES


TIER = {1024: 'short', 8192: 'short', 16384: 'medium', 32768: 'long', 65536: 'xlong'}


def read_rows(path, delimiter=','):
    if path.exists():
        with path.open(newline='', encoding='utf-8-sig') as source:
            yield from csv.DictReader(source, delimiter=delimiter)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    audit = {(x['mode'], x['input_tokens'], x['concurrency'], x['repeat']): x for x in json.loads((root / 'runtime-audit.json').read_text())}
    measured = {(x['mode'], int(x['input_tokens']), int(x['concurrency']), x['repeat']): x for x in read_rows(root / 'summary.csv')}
    progress = {}
    for path in (root / 'serial-status.tsv', root / 'concurrent-status.tsv'):
        for row in read_rows(path, '\t'):
            level = int(row.get('concurrency', 1))
            progress[row['mode'], row['length'], level, 'r'+row['round']] = row['status']
    rows = []
    for length, levels in SIZES.items():
        for level in levels:
            for mode in ('C',):
                for number in range(1, 4):
                    repeat = f'r{number}'
                    key = (mode, length, level, repeat)
                    status = progress.get((mode, str(length), level, repeat))
                    status = status or progress.get((mode, 'all' if level == 1 else TIER[length], 1 if level == 1 else 0, repeat)) or 'pending'
                    runtime = audit.get(key, {})
                    benchmark = measured.get(key, {})
                    if benchmark:
                        verdict = 'verified' if runtime.get('mode_verified') else 'mode_evidence_missing'
                    elif status in ('preflight_failed', 'startup_failed', 'skipped_startup_failure', 'failed'):
                        verdict = status
                    else:
                        verdict = status if status in ('warming', 'measuring') else 'pending'
                    rows.append(dict(mode=mode, input_tokens=length, output_tokens=1024, concurrency=level, repeat=repeat,
                                     orchestration_status=status, verdict=verdict, success=benchmark.get('success',''),
                                     failed=benchmark.get('failed',''), server_log=runtime.get('server_log','')))
    with (root / 'coverage.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'{sum(row["verdict"] == "verified" for row in rows)}/{len(rows)} planned rounds verified')


if __name__ == '__main__':
    main()
