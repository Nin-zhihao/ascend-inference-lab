"""Check mode evidence for each completed formal benchmark round."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re


FULL = re.compile(r'\|\s*\d+\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*FULL\s*\|\s*(\d+)\s*\|')
LOG_TIME = re.compile(r'\b(\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b')


def audit(root, summary):
    with summary.open(newline='', encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            mode, size, concurrency, repeat = (row[key] for key in ('mode', 'input_tokens', 'concurrency', 'repeat'))
            run = root / 'runs' / mode / size / f'c{concurrency}' / repeat
            manifest = dict(line.split('=', 1) for line in (run / 'manifest.txt').read_text().splitlines() if '=' in line)
            if 'SERVER_LOG' in manifest:
                server = root / 'servers' / Path(manifest['SERVER_LOG']).name
                if not server.exists():
                    server = root / server.name
            elif mode == 'C' and repeat == 'r1' and concurrency == '1':
                server = root / 'preflight-C-seq1.log'
            else:
                server = root / 'servers' / f'{mode}-{repeat}.log'
            server_text = server.read_text(errors='replace') if server.exists() else ''
            window = run / 'server-window.log'
            if window.exists():
                window_text = window.read_text(errors='replace')
            else:
                samples = [datetime.fromisoformat(line) for line in (run / 'resources.txt').read_text().splitlines() if re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d', line)]
                if samples:
                    from datetime import UTC
                    start, end = [sample.astimezone(UTC).strftime('%m-%d %H:%M:%S') for sample in (samples[0], samples[-1])]
                    window_text = '\n'.join(line for line in server_text.splitlines() if (stamp := LOG_TIME.search(line)) and start <= stamp[1] <= end)
                else:
                    window_text = ''
            if mode == 'C' and 'enforce_eager=True' in server_text:
                server_text = ''
            captured = bool(re.search(r'Graph capturing finished|Capturing CUDA graphs.*100%', server_text))
            replays = [(int(shape), int(count)) for shape, count in FULL.findall(window_text)]
            replay_steps = sum(count for _, count in replays)
            replay_sizes = sorted({shape for shape, count in replays if count})
            non_graph_steps = sum(map(int, re.findall(r'\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*NONE\s*\|\s*(\d+)\s*\|', window_text)))
            target_sizes = list(range(3, 3 * int(concurrency) + 1, 3)) if mode == 'C' else []
            kv_capacity = re.search(r'NPU KV cache size: ([0-9,]+) tokens', server_text)
            capture_sets = [set(map(int, re.findall(r'\d+', sizes))) for sizes in re.findall(r'Capture sizes: \[([^]]+)\]', server_text)]
            covered = any(set(target_sizes) <= sizes for sizes in capture_sets) if target_sizes else True
            if mode == 'A':
                mode_verified = 'enforce_eager=True' in server_text and not replay_steps and float(row['drafts']) == 0
            else:
                expected_mtp = float(row['drafts']) > 0 if mode == 'C' else float(row['drafts']) == 0
                mode_verified = captured and replay_steps > 0 and expected_mtp and covered and target_sizes[-1] in replay_sizes
            yield dict(mode=mode, input_tokens=int(size), concurrency=int(concurrency), repeat=repeat, server_log=server.name,
                       graph_captured=captured, server_kv_capacity_tokens=int(kv_capacity[1].replace(',', '')) if kv_capacity else None, target_capture_sizes=target_sizes, capture_sizes_covered=covered, graph_full_steps_logged=replay_steps, graph_full_token_sizes=replay_sizes, max_target_replay_observed=bool(target_sizes and target_sizes[-1] in replay_sizes), non_graph_steps_logged=non_graph_steps, drafts=float(row['drafts']), mode_verified=mode_verified)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    rows = list(audit(args.root, args.root / 'summary.csv'))
    (args.root / 'runtime-audit.json').write_text(json.dumps(rows, indent=2)+'\n')
    print(f'{sum(row["mode_verified"] for row in rows)}/{len(rows)} rounds have mode evidence')


if __name__ == '__main__':
    main()
