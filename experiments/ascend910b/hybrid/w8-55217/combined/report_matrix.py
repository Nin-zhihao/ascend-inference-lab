"""Publish the observed full matrix, including cells that failed or are still queued."""
import argparse
import csv
import json
from pathlib import Path

ARMS = {'B0': '全驻留 Graph', 'P': '社区分页 Graph', 'PR': '联合分页 Graph',
        'H1': '联合分页和 CPU INT8', 'V-G': 'vLLM Graph', 'V-M': 'vLLM Graph + MTP2'}
CONCURRENCY = (1, 2, 4, 8, 16)
SHAPES = ([(1024, 128, c) for c in (4, 8, 16)] +
          [(n, 1024, c) for n in (1024, 2048, 4096, 8192, 16384, 32768) for c in CONCURRENCY])


def token_hashes(state, row):
    if row['status'] != 'measured':
        return {}
    path = state / row['round'] / row['arm'] / row['cell'] / row['attempt']
    return {v['seq']: v['ids_sha256'] for line in (path / 'requests.jsonl').open() if (v := json.loads(line))['ok']}


def format_number(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def report(state):
    progress = json.loads((state / 'progress.json').read_text())
    measurements = progress['medians']
    comparisons = {}
    known = {(r['round'], r['arm'], r['cell']): r for r in progress['cells']}
    for (round_name, arm, cell), row in known.items():
        b0 = known.get((round_name, 'B0', cell))
        if arm == 'B0' or b0 is None or row['status'] != 'measured' or b0['status'] != 'measured':
            continue
        lhs, rhs = token_hashes(state, b0), token_hashes(state, row)
        joined = lhs.keys() & rhs.keys()
        summaries = comparisons.setdefault((arm, cell), [0, 0])
        summaries[0] += sum(lhs[i] == rhs[i] for i in joined)
        summaries[1] += len(joined)
    csv_path = state / 'report.csv'
    header = ['arm', 'input', 'output', 'concurrency', 'complete_rounds', 'round_1', 'round_2', 'round_3',
              'committed_tok_s', 'steady_decode_tok_s', 'ttft_p50_s', 'ttft_p95_s', 'tpot_p50_ms',
              'tpot_p95_ms', 'e2e_p50_s', 'e2e_p95_s', 'peak_running', 'peak_hbm_mib',
              'net_non_kv_hbm_mib', 'peak_rss_kib', 'ratio_vs_b0', 'equal_kv_gdn', 'matching_sequences', 'paired_sequences']
    display = []
    csv_temp = csv_path.with_suffix('.tmp')
    with csv_temp.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for length, output, c in SHAPES:
            cell = f'{length}-{output}-c{c}'
            for arm in ARMS:
                if arm.startswith('V-') and output != 128:
                    continue
                m = measurements.get(f'{arm}/{cell}', {})
                statuses = [known.get((f'round-{n}', arm, cell), {}).get('status', 'pending') for n in (1, 2, 3)]
                agreement = comparisons.get((arm, cell), (None, None))
                writer.writerow([arm, length, output, c, m.get('rounds', 0), *statuses,
                                 *(m.get(k) for k in ('throughput', 'steady_decode', 'ttft_p50', 'ttft_p95',
                                    'tpot_ms_p50', 'tpot_ms_p95', 'e2e_p50', 'e2e_p95', 'peak_running',
                                    'peak_hbm_mib', 'net_non_kv_hbm_mib', 'peak_rss_kib', 'ratio_vs_B0', 'equal_kv_gdn')),
                                 *agreement])
                if output == 128 or (length in (8192, 16384) and c in (8, 16)):
                    ratio = m.get('ratio_vs_B0')
                    display.append(f"|{length}→{output} C{c}|{ARMS[arm]}|{m.get('rounds', 0)}/3|"
                                   f"{format_number(m.get('throughput'))}|{format_number(m.get('steady_decode'))}|"
                                   f"{format_number(100 * ratio if ratio is not None else None, 1)}|"
                                   f"{format_number(m.get('peak_hbm_mib'), 0)}|")
    csv_temp.replace(csv_path)
    status = progress['statuses']
    lines = ['# 910B W8 联合优化实测', '',
             f"已完整采集 **{status.get('measured', 0)} / {progress['expected']}** 个计时格。",
             f"已记录 {status.get('incomplete', 0)} 个请求未完整的格子，"
             f"{status.get('error', 0)} 个异常格，{status.get('unmeasured', 0)} 个服务未就绪的格子。", '',
             '每格汇总使用已完成轮次的中位数。相对原生比例以同一负载的 SGLang 全驻留 Graph 为参照。',
             '稳态 Decode 使用整格中间 60% 的客户端窗口，扣除每条请求的第一个提交 token。',
             '完整逐格数据、内存、P50/P95、有效并发和输出序列一致率见 `report.csv`。', '',
             '|负载|配置|完成轮次|整轮 tok/s|稳态 Decode tok/s|原生比例 %|峰值 HBM MiB|',
             '|---|---|---:|---:|---:|---:|---:|', *display, '']
    doc = state / 'REPORT.md'
    doc_temp = doc.with_suffix('.tmp')
    doc_temp.write_text('\n'.join(lines), encoding='utf-8')
    doc_temp.replace(doc)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('state', type=Path)
    report(parser.parse_args().state)
