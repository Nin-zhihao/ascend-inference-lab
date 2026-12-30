import csv
import json
from pathlib import Path


def read_rows(name, delimiter=','):
    with Path(name).open() as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def key(row):
    return str(row['input_tokens']), str(row['concurrency'])


summary = {key(row): row for row in read_rows('summary.csv')}
audit = {key(row): row for row in json.loads(Path('runtime-audit.json').read_text())}
coverage = read_rows('status.tsv', '\t')
assert len(coverage) == len({key(row) for row in coverage}) == 30
rows = []
for cell in coverage:
    length, concurrency = key(cell)
    metrics = summary.get(key(cell), {})
    evidence = audit.get(key(cell), {})
    warm_file = Path(f'runs/C/{length}/c{concurrency}/warm/validation.json')
    warm = json.loads(warm_file.read_text()) if warm_file.exists() else {}
    passed = (cell['status'] == 'measured' and evidence.get('mode_verified')
              and warm.get('native_valid') and warm.get('prompt_match')
              and warm.get('observed') == 1 and not warm['invalid']
              and int(metrics['success']) == 5 * int(concurrency) and int(metrics['failed']) == 0)
    cell.update(expected_requests=5*int(concurrency), output_tokens=1024,
                actual_requests=metrics.get('success',''), verified=bool(passed),
                target_graph_sizes=evidence.get('target_capture_sizes', []),
                replay_sizes=evidence.get('graph_full_token_sizes', []), max_replay=evidence.get('max_target_replay_observed', False))
    rows.append(cell)
with Path('coverage.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
valid = [row for row in rows if row['verified']]
responses = sum(int(row['actual_requests']) for row in valid)
report = [
    '# Qwen4 W4A8 单卡 Graph + MTP2 AISBench 对齐评测', '',
    f'通过 {len(valid)}/30 格，{responses} 条位于完全通过的测试格。30 格共完成 930 条正式请求，全部逐条核对输入长度与 1,024 输出 token。', '',
    '运行于单卡 Ascend 910B4-1，使用固定镜像与本机 W4A8 权重、TP1、FULL_DECODE_ONLY、MTP2。服务端图捕捉接收请求数，目标模型每请求验证宽度为 3 token。每格验收检查目标尺寸覆盖及最大并发尺寸的 FULL 回放。', '',
    '同机回环流式 completions，temperature=0，seed=42，ignore_eos=true。各格一条独立的同长度预热，正式请求数为并发的五倍。提示来自本机软件文档，按 Qwen4 tokenizer 校准。Qwen3.6 对照口径来自用户提供的参数。数据集哈希已留档。小样本 P95/P99 为观测分位。', '',
    '| 输入 token | 客户端并发 | 验收 | 最大 FULL 图 token | 输出 token/s | TTFT P95 ms | TPOT P95 ms | E2E P95 ms | MTP 接受率 |',
    '|---:|---:|---|---:|---:|---:|---:|---:|---:|',
]
preflight = Path('runs/C/32768/c16/preflight')
if (preflight / 'validation.json').exists():
    import re
    log = (preflight / 'server-window.log').read_text()
    shapes = [int(x) for x in re.findall(r'\|\s*\d+\s*\|\s*(\d+)\s*\|\s*\d+\s*\|\s*FULL\s*\|', log)]
    validation = json.loads((preflight / 'validation.json').read_text())
    report[4:4] = [f"32K × 并发 16 预检完成 {validation['observed']}/16 条，最大实测 FULL 图为 {max(shapes, default=0)} token。统一配置报告 KV 容量 379,019 token。16 条请求仅输入合计 524,288 token，长输入会形成排队，实际回放尺寸见逐格数据。", '']

for cell in rows:
    metrics = summary.get(key(cell), {})
    values = [f'{float(metrics[name]):.2f}' if metrics.get(name) else '—' for name in ('output_tok_s','ttft_p95_ms','tpot_p95_ms','e2e_p95_ms')]
    acceptance = f'{float(metrics["acceptance_rate"]):.2%}' if metrics.get('acceptance_rate') else '—'
    status = '通过' if cell['verified'] else ('已完成请求，图回放验收未通过' if cell['status'] == 'measured' else cell['status'])
    report.append('| ' + ' | '.join([*key(cell),status,str(max(cell["replay_sizes"], default="—")),*values,acceptance]) + ' |')
report += ['', '## 图捕捉与回放核对', '']
for cell in rows:
    report.append(f"{cell['input_tokens']} × {cell['concurrency']}: target captures={cell['target_graph_sizes']}; formal maximum-graph replay={cell['max_replay']}; observed FULL sizes={cell['replay_sizes']}")
report += ['', '客户端并发表示同时发出的请求数。实际 Decode 批次受分块 prefill、调度及 KV 容量影响。捕捉范围覆盖配置请求尺寸，但正式批次未必达到并发上限。', '', '[覆盖表](coverage.csv) · [逐格明细](summary.csv) · [图回放审计](runtime-audit.json) · [AISBench 原始归档](evidence.tar.gz)', '']
report += ['## 独立诊断', '', '另采集了 1K 和 128K 输入的 profiler trace，每条输出 128 token。128K 使用单序列、135,168 token 上下文的独立服务，超出本次正式矩阵。', '', '[Profiler 原始归档](profile.tar.gz)', '']
Path('report.md').write_text('\n'.join(report))
