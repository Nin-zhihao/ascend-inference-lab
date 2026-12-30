import argparse
import json
from pathlib import Path


def render(folder):
    verdict = json.loads((folder / 'verdict.json').read_text())
    rows = json.loads((folder / 'metrics.json').read_text())
    lines = ['# KV 卸载精度评测报告', '', f"- 状态：**{verdict['status']}**",
             f"- 比较记录：{len(rows)}，耗时：{verdict['elapsed_seconds']:.1f} 秒"]
    if verdict.get('error'):
        lines.append('- 原因：' + verdict['error'])
    limited = sorted({r['sample_id'] for r in rows if r.get('truncated')})
    if limited:
        lines.append('- 用满输出预算（length）：' + '、'.join(limited) + '。该项触发告警，不单独判为任务退化。')
    if rows:
        reads = {r['batch_id']:r['ssd_read_bytes'] for r in rows if r['path']=='ssd'}
        exact = sum(r['comparison']['exact'] for r in rows)
        lines.append(f'- 与配对参考输出 token 完全一致：{exact}/{len(rows)}。SSD 阶段引擎读取 {sum(reads.values()):,} 字节。')
    for path in sorted((folder/'logs').glob('*.jsonl')):
        with path.open(encoding='utf8') as stream:
            try:
                header, service = json.loads(next(stream)), json.loads(next(stream))
                lines.append(f"- {path.stem} 容器：`{header['cpuset']}`，进程：`{service['affinity']}`")
            except (StopIteration, KeyError, ValueError):
                lines.append(f'- {path.stem} 采集不完整')
    lines += ['', '并发读量为整批 EngineCore read_bytes 增量，同一批次仅计一次。分叉位置从 1 开始。', '',
              '| 样本 | 路径 | 批次 | 状态 | golden | control | candidate | 首次分叉 | 外部 token | 读字节 |',
              '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        c = r.get('comparison', {})
        fields = [r['sample_id'],r['path'],r['batch_id'],r.get('resolution', r['status']),r['golden_score'],
                  r['control_score'],r['candidate_score'],c['first_difference'],r['external_kv_transfer'],r['ssd_read_bytes']]
        lines.append('| ' + ' | '.join('-' if v is None else str(v) for v in fields) + ' |')
    path = folder / 'report.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf8')
    return path


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    print(render(p.parse_args().input))
