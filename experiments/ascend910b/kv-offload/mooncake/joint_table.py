"""从 joint-summary.json 导出实测与评审模板，保留既有工作簿。"""
import json
from pathlib import Path
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

BASE = Path(__file__).resolve().parent
RUNS = {
    1024: ['GM-dkuwrd9y', 'GS-gv7m3saj', 'GMS-gk08xmv2'],
    128: ['G-o_nx50ch', 'GM-io3j2e8c', 'GS-3csnf32e', 'GMS-jma77yaj'],
}
NAMES = {'G': '仅图', 'GS': '图 + 卸载', 'GM': '图 + MTP2', 'GMS': '图 + MTP2 + 卸载'}


def sheet(book, name, title, notes, headers, widths):
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'C5'
    for row, text, bg, fg in [(1, title, '123552', 'FFFFFF'), (2, notes, 'D9E9F4', '143754')]:
        ws.merge_cells(start_row=row, end_row=row, start_column=1, end_column=len(headers))
        cell = ws.cell(row, 1, text)
        cell.font = Font(name='Microsoft YaHei', size=14 if row == 1 else 10, bold=row == 1, color=fg)
        cell.fill = PatternFill('solid', fgColor=bg)
        cell.alignment = Alignment(vertical='center', indent=1, wrap_text=True)
        ws.row_dimensions[row].height = 34
    ws.row_dimensions[3].height = 6
    for j, (label, width) in enumerate(zip(headers, widths, strict=True), 1):
        cell = ws.cell(4, j, label)
        ws.column_dimensions[cell.column_letter].width = width
        cell.fill = PatternFill('solid', fgColor='116963')
        cell.font = Font(name='Microsoft YaHei', bold=True, color='FFFFFF', size=10)
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[4].height = 36
    return ws


def entry(ws, values, formats):
    ws.append(values)
    ws.row_dimensions[ws.max_row].height = 26
    for c, fmt in zip(ws[ws.max_row], formats, strict=True):
        c.font = Font(name='Microsoft YaHei', size=10, color='173754')
        c.fill = PatternFill('solid', fgColor='E9F3F4' if c.row % 2 else 'F4F7FB')
        c.alignment = Alignment(horizontal='center', vertical='center')
        c.number_format = fmt


def export(target):
    data = json.loads((BASE / 'joint-summary.json').read_text(encoding='utf8'))
    book = Workbook()
    book.remove(book.active)
    results = sheet(book, '联合实测', '单卡 910B4-1   |   Qwen3.6-35B-A3B W8A8   ·   8,576 token 续问',
                    'vLLM-Ascend 0.30.0，12 会话轮转，每批 4 条，每配置一轮。整轮包含首问及 12 秒等待。容器主存含文件页；结果仅供研发评审。',
                    ['输出', '方案', '平均首字 s', 'TPOT ms', '平均回答 s', '续问 token/s', '整轮 token/s', '显存 GiB', '主存 GiB', '外部恢复 token', '检索正确', '运行编号'],
                    [10, 24, 14, 13, 14, 16, 16, 13, 13, 18, 13, 22])
    delta = sheet(book, '增量对照', '分别计算开启卸载和开启 MTP2 的收益',
                  '两行的候选均为图 + MTP2 + 卸载。正数表示改善，负数表示回退。单轮观测不能证明稳定增益。',
                  ['输出', '对照', '新增功能', '首字缩短', 'TPOT 缩短', '回答缩短', '续问吞吐提升', '整轮吞吐提升'],
                  [12, 24, 19, 16, 16, 16, 19, 19])
    for length, runs in RUNS.items():
        for run in runs:
            v = data[run][str(length)]
            r = v['follow']
            assert not (v['errors'] or v['first_code_leaks'] or v['cross_session_codes'])
            entry(results, [length, NAMES[v['arm']], r['ttft']/1000, r['tpot'], r['e2e']/1000,
                            r['output_tok_s'], v['tok_s'], v['hbm_mib']/1024, v['ram_gib'],
                            r['source']['external_kv_transfer'], '12/12', run],
                  ['#,##0', '@', '0.000', '0.00', '0.000'] + ['0.00']*4 + ['#,##0', '@', '@'])
        b = data[runs[-1]][str(length)]
        for run, feature in zip(runs[-3:-1], ['KV 卸载', 'MTP2'], strict=True):
            a = data[run][str(length)]
            gains = [1-b['follow'][k]/a['follow'][k] for k in ('ttft', 'tpot', 'e2e')]
            entry(delta, [length, NAMES[a['arm']], feature, *gains,
                          b['follow']['output_tok_s']/a['follow']['output_tok_s']-1, b['tok_s']/a['tok_s']-1],
                  ['#,##0', '@', '@'] + ['+0.0%;[Red]-0.0%;0.0%']*5)
    plan = sheet(book, '八档矩阵（待测）', '评审模板   |   12 会话轮转，固定输出 1,024 token',
                 'A = 图 + MTP2，B = A + KV 卸载。空白表示尚未测量。实际并发低于 4 时另列。缩短率和提升率均以正值表示改善。',
                 ['输入', '状态', '输入 token', '输出 token', 'A 首字 s', 'B 首字 s', '首字缩短', 'A 回答 s', 'B 回答 s', '回答缩短', 'A token/s', 'B token/s', '吞吐提升', 'A TPOT ms', 'B TPOT ms'],
                 [11, 12, 15, 15, 13, 13, 14, 13, 13, 14, 14, 14, 14, 15, 15])
    for i, k in enumerate([1, 2, 4, 8, 16, 32, 64, 128], 5):
        fields = [f'{k}K', '待测', k*1024, 1024]
        fmts = ['@', '@', '#,##0', '#,##0']
        for a, b, sign in [('E', 'F', -1), ('H', 'I', -1), ('K', 'L', 1)]:
            fields.extend([None, None, f'=IF(AND({a}{i}>0,{b}{i}>0),({b}{i}/{a}{i}-1)*({sign}),"")'])
            fmts.extend(['0.000', '0.000', '+0.0%;[Red]-0.0%;0.0%'])
        entry(plan, fields + [None, None], fmts + ['0.00', '0.00'])
    with target.open('xb') as stream:
        book.save(stream)


if __name__ == '__main__':
    export(Path(sys.argv[1]))
