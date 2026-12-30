"""Render the six-mode W8 stock measurements from independent audit output."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
MODES = ('eager-no-mtp', 'eager-mtp1', 'eager-mtp2', 'graph-no-mtp', 'graph-mtp1', 'graph-mtp2')
NAMES = ('Eager，MTP 关闭', 'Eager，MTP1', 'Eager，MTP2', 'ACL Graph，MTP 关闭', 'ACL Graph，MTP1', 'ACL Graph，MTP2')


def render(audit):
    rows = audit['modes']
    text = '''# W8 全驻留原版的 ACL Graph 和 MTP 筛选

第 244 次窗口用冻结的 W8A8 checkpoint 和固定 vLLM-Ascend v0.30.0 镜像，
在 910B / arch22 上运行 TP1、MRV2，无前缀缓存和固定 8 GiB KV。上限为
16 条序列和每批 4,096 token。六档分别先热身，用同批 1,024/32 混合领域短
输入测 C4/C8/C16。每格样本数等于并发，吞吐是提交的输出 token/s，延迟为 ms。

W4/W8 两份 checkpoint 都有 40 层目标模型和 1 层 MTP。索引、量化描述与
safetensors header 交叉核对：每份均含 785 个 MTP 张量，都是 BF16/`FLOAT`；
768 个来自 256 个专家的三份矩阵，其余 17 个是其它 MTP 权重。两份配置都
使用共享 embedding。见 `audit_stock_mtp_inventory.py` 与 `stock-mtp-inventory.jsonl`。
这里的 MTP2 是复用同一层执行两步 draft，MTP1 执行一步。

| 原版模式 | C4 吞吐 | C8 吞吐 | C16 吞吐 | C8 P95 TTFT / TPOT / E2E | 图池 GiB | 结果 |
|---|---:|---:|---:|---|---:|---|
'''
    total = 0
    for mode, name in zip(MODES, NAMES, strict=True):
        row = rows[mode]
        cells = row.get('cells')
        if not cells:
            text += f'| {name} | — | — | — | — | — | {row["status"]} |\n'
            continue
        total += sum(c['workload']['valid'] for c in cells)
        tp = ' | '.join(f'{c["workload"]["output_tokens_s"]:.2f}' for c in cells)
        m = cells[1]['workload']['metrics']
        tail = ' / '.join(f'{m[k]["p95"]*factor:.1f}' for k, factor in [('ttft_s', 1000), ('tpot_ms', 1), ('e2e_s', 1000)])
        graph = ', '.join(map(str, row['graph_memory_log_gib'])) or '—'
        text += f'| {name} | {tp} | {tail} | {graph} | {row["status"]} |\n'
    text += f'\n本次短档计入 {total} 个成功请求。\n\n'
    text += '| 原版模式 | C4/C8/C16 精确目标形状 FULL 回放 | C4/C8/C16 draft 接受 / 提议 token |\n|---|---|---|\n'
    for mode, name in zip(MODES, NAMES, strict=True):
        row = rows[mode]
        if 'cells' not in row:
            continue
        cells = row['cells']
        replays = ' / '.join(str(c['target_matching_full_replays']) for c in cells)
        acceptance = '、'.join(f'{c["counters"]["num_accepted_tokens"]}/{c["counters"]["num_draft_tokens"]}' for c in cells)
        text += f'| {name} | {replays} | {acceptance} |\n'
    text += '''
图 + MTP2 保留为联合档目标。C16 的图 + MTP 关闭另作高吞吐对照。
这里是三档短测，实际图回退与 draft prefill/decode 形状均见审计 JSON。
MTP2 的完整 `n=1..16` 原版短形状探针另见 `GRAPH-MTP.md`，不能替代候选
覆盖或正式吞吐。W4 的同协议结果见 `W4-STOCK-MODES.md`。

原始窗口证据 `w8-stock-modes-244-raw.tar.gz`，独立复算
`w8-stock-modes-244-audit.json`，生产核验 `production-restored-w8-244.json`。
'''
    return text


if __name__ == '__main__':
    with (ROOT / 'W8-STOCK-MODES.md').open('x', encoding='utf-8', newline='\n') as out:
        out.write(render(json.loads((ROOT / 'w8-stock-modes-244-audit.json').read_bytes())))
