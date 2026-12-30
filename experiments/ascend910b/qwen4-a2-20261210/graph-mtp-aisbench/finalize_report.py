"""Assemble the final report from the matrix and independently captured traces."""

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import tarfile


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        return list(csv.DictReader(source))


def profile_section(root):
    archive = root / 'profile.tar.gz'
    if not archive.is_file():
        return ['独立 NPU 采集缺少归档。具体失败见 `profile-driver.log` 与 `profile-server.log`。']
    request_sizes = [json.loads(path.read_text())['usage'] for path in sorted(root.glob('profile-request-*.json'))]
    lines = ['采集请求的输入/输出 token 为 ' + (', '.join(f"{usage['prompt_tokens']}/{usage['completion_tokens']}" for usage in request_sizes) or '待复核') + '。',
             '使用独立服务进程的 Torch NPU Profiler，Level1 + PipeUtilization。以下百分比以各采集窗口累计 kernel 耗时为分母。', '']
    with tarfile.open(archive, 'r:gz') as bundle:
        files = bundle.getmembers()
        for member in sorted((m for m in files if m.name.endswith('/op_statistic.csv')), key=lambda m: m.name):
            directory = member.name.rsplit('/', 1)[0]
            siblings = {m.name.rsplit('/', 1)[-1] for m in files if m.name.startswith(directory + '/')}
            if not {'kernel_details.csv', 'trace_view.json'} <= siblings:
                lines.append(f'`{directory}` 缺少流水表或 trace。')
            with bundle.extractfile(member) as stream:
                operators = list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))
            operators.sort(key=lambda row: float(row['Total Time(us)']), reverse=True)
            lines += [f'`{directory}`', '', '| 算子 | 次数 | 累计耗时 ms | 占比 |', '|---|---:|---:|---:|']
            for operator in operators[:5]:
                lines.append(f"| {operator['OP Type']} | {operator['Count']} | {float(operator['Total Time(us)']) / 1000:.2f} | {operator['Ratio(%)']}% |")
            lines.append('')
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    coverage = rows(root / 'coverage.csv')
    results = rows(root / 'summary.csv')
    counts = Counter(row['verdict'] for row in coverage)
    verified = {(row['mode'], row['input_tokens'], row['concurrency'], row['repeat']) for row in coverage if row['verdict'] == 'verified'}
    accepted = [row for row in results if (row['mode'], row['input_tokens'], row['concurrency'], row['repeat']) in verified]
    details = [f'- `{status}` · {count} 轮' for status, count in sorted(counts.items())]
    if accepted:
        peak = max(accepted, key=lambda row: float(row['output_tok_s']))
        details += ['', f"单轮最高输出吞吐为 **{float(peak['output_tok_s']):.2f} token/s**，输入 {int(peak['input_tokens']):,} token，并发 {peak['concurrency']}。"]
        longest = [row for row in accepted if row['input_tokens'] == '131072' and row['concurrency'] == '1']
        if longest:
            from statistics import median
            throughput = median(float(row['output_tok_s']) for row in longest)
            ttft = median(float(row['ttft_p95_ms']) for row in longest) / 1000
            details += [f"128K 输入、并发 1 已核验 {len(longest)} 轮，输出吞吐轮次中位数 {throughput:.2f} token/s，TTFT P95 的轮次中位数 {ttft:.2f} s。"]

    c1 = [row for row in accepted if row['input_tokens'] == '1024' and row['concurrency'] == '1']
    c8 = [row for row in accepted if row['input_tokens'] == '1024' and row['concurrency'] == '8']
    if c1 and c8:
        from statistics import median
        scaling = median(float(row['output_tok_s']) for row in c8) / median(float(row['output_tok_s']) for row in c1)
        details += [f'1K 输入从并发 1 提高到并发 8 后，聚合输出吞吐的轮次中位数为原来的 {scaling:.2f} 倍。']
    resource_samples = [int(row['hbm_peak_mib']) for row in accepted if row.get('hbm_peak_mib')]
    if resource_samples:
        details += [f'正式窗口 HBM 采样峰值 {max(resource_samples):,} MiB，累计 preemption {sum(int(float(row["preemptions"])) for row in accepted)} 次。']

    evidence_missing = [row for row in coverage if row['verdict'] != 'verified']
    gap_lines = ['| 输入 token | 并发 | 轮次 | 状态 |', '|---:|---:|:---:|---|']
    gap_lines.extend(f"| {row['input_tokens']} | {row['concurrency']} | {row['repeat']} | {row['verdict']} |" for row in evidence_missing)
    ending = (root / 'npu-after.txt').read_text() if (root / 'npu-after.txt').exists() else ''
    idle = 'No running processes found' in ending
    deployment = [
        '## 部署与负载', '',
        '单卡 Ascend 910B4-1，64 GiB HBM，TP1、纯文本、BF16 + W4A8。vLLM Ascend 镜像中的 CANN 为 9.3.0.P253，客户端 AISBench 为 3.1.20260630。镜像 digest、HDK 和实际运行参数随原始结果归档。', '',
        '服务使用 `FULL_DECODE_ONLY` 和 MTP3，关闭前缀缓存，使用分块 prefill。MTP3 的目标模型以四 token 验证宽度捕捉 Decode 图，并发 N 覆盖 `4 × (1..N)`。验收同时核对实际 FULL Decode 回放和 MTP 草稿计数。分块 prefill 会在日志中出现非图步骤。', '',
        '六档输入为 1K、8K、16K、32K、64K、128K，全部正式请求固定输出 1,024 token。请求经同机回环发送，同一负载复用相同文本和顺序。预热独立运行。AISBench 的 ITL 描述流式事件间隔，MTP 可能一次发送多个 token，逐输出 token 的速度同时参考 TPOT。', '',
    ]
    lines = ['# Qwen4-35B-A3B W4A8 单卡 AISBench 性能报告', '',
             f'核验通过 {counts["verified"]}/{len(coverage)} 轮，合计 {sum(int(row["success"]) for row in accepted)} 条定长正式请求。', '', *details, '',
             '按 [测试计划及最新验收口径](../graph-mtp-aisbench-plan.md)执行。图尺寸的配置单位和已执行证据见 `report-draft.md`，原生逐请求和汇总见 `evidence.tar.gz`。', '',
             *deployment, (root / 'tables.md').read_text(), '', '## 未通过核验的轮次', '', *(gap_lines if evidence_missing else ['全部计划轮次通过核验。']), '', '## 独立 NPU 采集', '', *profile_section(root), '',
             '## 结束状态', '', f'NPU 空闲状态核验 · {"通过" if idle else "未证实"}。', '',
             '逐轮有效性以 [coverage.csv](coverage.csv) 和 [runtime-audit.json](runtime-audit.json) 为准。[summary.csv](summary.csv) 同时保留此前 eager 历史数据。', '', '[AISBench 原始结果和运行环境](evidence.tar.gz) · [独立 profiler 归档](profile.tar.gz)', '']
    (root / 'performance-report.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
