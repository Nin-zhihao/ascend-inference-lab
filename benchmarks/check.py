"""Offline checks for the published snapshot. No model or device required."""
import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return (ROOT / path).read_text(encoding='utf-8-sig')


def rows(path):
    return list(csv.DictReader(read(path).splitlines()))


def check_links():
    docs = [p for p in ROOT.rglob('*.md') if not any(
        x.startswith('.') for x in p.relative_to(ROOT).parts)]
    images = set()
    count = 0
    for doc in docs:
        for url in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)', read(doc)):
            link = urlsplit(url.strip('<>'))
            if link.scheme in ('https', 'http', 'mailto') or not link.path:
                continue
            path = (doc.parent / unquote(link.path)).resolve()
            if not path.is_relative_to(ROOT) or not path.exists():
                raise ValueError((doc, url))
            count += 1
            if path.suffix == '.svg':
                images.add(path)
    figures = set((ROOT / 'assets').rglob('*.svg'))
    assert len(figures) >= 8 and figures <= images
    for path in figures:
        assert ET.parse(path).getroot().tag.endswith('}svg')
    inventory = rows('archive/documents.csv')
    assert len({x['path'] for x in inventory}) == len(inventory) == 115
    assert all(x['class'] in set('ABCDEF') and (ROOT / x['path']).is_file() for x in inventory)
    print(len(docs), 'documents;', count, 'relative links;', len(figures), 'figures')


def check_data():
    pages = [read(name) for name in ('README.md', 'README.en.md')]
    summary = rows('benchmarks/results/summary.csv')
    assert len(summary) == 10
    sweep = read('docs/kv-offloading/README.md')
    line, = [s for s in sweep.splitlines() if s.startswith('| 续问吞吐变化')]
    assert line.split('|')[2:-1] == [f" {float(r['续问 tok/s Δ%']):+.2f}% ".replace('-', '−')
                                      for r in summary[:8]]
    raw = rows('benchmarks/results/arm.csv')
    assert len(raw) == 28
    fields = ['首字 ms', '首字 P95 ms', 'TPOT ms', '回答 ms', '续问 tok/s',
              '整轮 tok/s', '外部恢复', '显存 GiB', '主存 GiB']
    for col, c in enumerate(('16', '8')):
        runs = {(r['方案'], r['轮次']): r for r in raw if r['并发'] == c}
        for i, field in enumerate(fields):
            def value(arm, n):
                row = runs[arm, str(n)]
                if field == '外部恢复':
                    return 100 * int(row[field]) / (int(row['样本数']) * int(row['输入']))
                return float(row[field]) / (1000 if i in (0, 1, 3) else 1)

            pairs = [(value('GM', n), value('GMS', n)) for n in (1, 2, 3)]
            expected = [round(median(side), 2) for side in zip(*pairs)]
            if i in (0, 3, 4, 5):
                expected.append(round(median(100 * (b/a - 1) for a, b in pairs), 2))
            for page in pages:
                table = [s for s in page.splitlines() if s.startswith('|') and ' → ' in s][1:]
                cell = table[i].split('|')[2 + col].replace('−', '-')
                assert list(map(float, re.findall(r'-?\d+(?:\.\d+)?', cell))) == expected, cell
    ratios = [float(r['paged_tok_s']) / float(r['baseline_tok_s'])
              for r in rows('benchmarks/results/moe.csv')]
    for page in pages + [read('docs/moe-offloading.md')]:
        assert f'{ratios[0]:.2f}' in page and f'{100*(1-ratios[1]):.2f}%' in page
    for page in pages:
        assert all(label in page for label in ('94/96', '95/96', '3/8', 'WARN', '0.45%'))
    smoke = Path('experiments/ascend910b/kv-offload/mooncake/accuracy-results/ruler-v2-smoke01')
    metrics = json.loads(read(smoke / 'metrics.json'))
    assert json.loads(read(smoke / 'verdict.json'))['status'] == 'WARN'
    assert len(metrics) == 8 and len({x['sample_id'] for x in metrics}) == 4
    assert sum(x['status'] == 'WARN' for x in metrics) == 6
    assert all(x['comparison']['exact'] and x['comparison']['top10_overlap'] == 1
               and x['golden_score'] == x['control_score'] == x['candidate_score'] == 100
               for x in metrics)
    print('Paired metrics, sweep, MoE ratios and RULER smoke OK')


if __name__ == '__main__':
    check_links()
    check_data()
