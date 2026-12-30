"""读取矩阵结果，分开输出初筛、复测和各指标增量。"""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


LABELS={'stage':'阶段','tokens':'输入','sessions':'会话数','scenario':'场景','order':'回访','follow':'并发',
        'arm':'方案','round':'轮次','n':'样本数','ttft':'首字 ms','tpot':'TPOT ms','e2e':'回答 ms','throughput':'续问 tok/s',
        'overall':'整轮 tok/s','active_tps':'扣除间隔 tok/s','ttft_p95':'首字 P95 ms','e2e_p95':'回答 P95 ms',
        'queue_ms':'排队 ms','hbm':'显存 GiB','ram':'主存 GiB','anon':'匿名 GiB','file':'文件页 GiB','disk_gib':'SSD GiB','ssd_buffer_mib':'SSD 缓冲 MiB','peak_temperature_c':'采样最高温度 °C',
        'local_cache_hit':'本地复用','external_kv_transfer':'外部恢复','local_compute':'重算','restored':'外部恢复会话数',
        'reuse':'复用率','acceptance':'预测接受率','read_mib':'容器读 MiB','nvme_mib':'NVMe 读 MiB','preemptions':'抢占',
        'external_cores':'容器外 CPU 核数','running_peak':'运行峰值','stream_peak':'各批最小流重叠峰值','target_seen':'并发证据','run':'运行编号'}
KEY=('stage','tokens','sessions','follow','scenario','order','output','kv_mib')
NAMES=['阶段','输入','会话数','并发','场景','顺序','输出','设备缓存 MiB']
FIELDS=['ttft','tpot','e2e','throughput','ttft_p95','e2e_p95']


def valid(row):
    return (row.get('performance_valid',True) and not row.get('errors') and not row.get('swap')
            and row.get('acl',True) and not row.get('write_errors') and not row.get('read_errors'))


def pairs(rows):
    groups=defaultdict(dict)
    for row in rows:
        if row['stage'] in ('smoke','capacity','freeze') or not valid(row):continue
        k=tuple(row[x] for x in KEY)+(row['round'],)
        groups[k][row['arm']]=row
    for k,arms in sorted(groups.items()):
        for base,arm in [('GM','GMS'),('G','GMS'),('G','GM')]:
            if base not in arms or arm not in arms:continue
            a,b=arms[base],arms[arm]
            if a['data_sha']!=b['data_sha'] or a['server']!=b['server'] or a.get('history_sha')!=b.get('history_sha'):raise ValueError(k)
            gains=[(b[f]/a[f]-1)*(1 if f=='throughput' else -1) for f in FIELDS]
            if k[0]!='E5':gains[-2:]=[None,None]
            dt=a['ttft']-b['ttft'];dp=b['tpot']-a['tpot']
            yield [*k,base+' → '+arm,*gains,dt,a['e2e']-b['e2e'],1+dt/dp if dt>0 and dp>0 else None,
                   a['target_seen'] and b['target_seen']]


def screening(rows,compare):
    # 初筛表按会话数分开显示，避免将相同输入长度但历史压力不同的结果拼在一起。
    index={tuple(r[x] for x in KEY)+(r['round'],r['arm']):r for r in rows if valid(r)}
    table=[['输入','会话数','并发','轮次','基线首字 s','卸载首字 s','首字缩短','基线回答 s','卸载回答 s','回答缩短',
            '基线 tok/s','卸载 tok/s','吞吐提升','基线重算','卸载重算','外部恢复','卸载组 SSD 缓冲 MiB','目标并发达成']]
    for r in sorted(compare,key=lambda x:(x[2],x[1],x[3],x[8])):
        if r[0] not in ('E1','E2','E3') or r[9]!='GM → GMS':continue
        a,b=[index[tuple(r[:9])+(arm,)] for arm in ('GM','GMS')]
        table.append([f'{r[1]//1024}K',r[2],r[3],r[8],a['ttft']/1000,b['ttft']/1000,r[10],a['e2e']/1000,b['e2e']/1000,r[12],
                      a['throughput'],b['throughput'],r[13],a.get('local_compute'),b.get('local_compute'),b.get('external_kv_transfer'),b.get('ssd_buffer_mib'),r[-1]])
    return table


def tables(rows):
    compare=list(pairs(rows))
    raw=[[LABELS.get(k,k) for k in LABELS]]+[[r.get(k) for k in LABELS] for r in rows if valid(r)]
    failed=[['运行编号','输入','并发','方案','错误数','排除原因']]+[
        [r['run'],r['tokens'],r['follow'],r['arm'],len(r.get('errors',[])),r.get('invalid_reason') or '检索、图、交换区或写入检查未通过']
        for r in rows if not valid(r)]
    delta=[NAMES+['轮次','对照 → 候选','首字缩短','TPOT 缩短','回答缩短','吞吐提升','P95 首字缩短','P95 回答缩短','首字节省 ms','回答节省 ms','临界输出长度','并发证据']]+compare
    stable=[['输入','并发','对照 → 候选','指标','三轮中位收益','最小收益','最大收益','复核结论']]
    by_key=defaultdict(list)
    for row in compare:
        if row[0]=='E5':by_key[row[1],row[3],row[9]].append(row)
    for k,entries in by_key.items():
        if {r[8] for r in entries}!={1,2,3}:continue
        verified=all(r[-1] for r in entries) and any(valid(r) and r.get('quality_ok') for r in rows if r['stage']=='E5' and (r['tokens'],r['follow'])==k[:2])
        for idx in range(10,16):
            vals=[r[idx] for r in entries]
            status='需要复核' if not verified else '稳定改善候选' if min(vals)>0 else '未见稳定改善'
            stable.append([*k,delta[0][idx],median(vals),min(vals),max(vals),status])
    effect=[['输入','会话数','C4 → C8 对照','首字收益差（百分点）','C4 节省 ms','C8 节省 ms']]
    for x in compare:
        if x[0]!='E1' or x[3]!=4 or not x[-1]:continue
        for y in compare:
            if y[:3]==x[:3] and y[3]==8 and y[4:10]==x[4:10] and y[-1]:
                effect.append([x[1],x[2],x[9],100*(y[10]-x[10]),x[16],y[16]])
    return {'卸载对照':screening(rows,compare),'并发收益差':effect,'研发初筛':[raw[0]]+[x for x in raw[1:] if x[0] not in ('E5','smoke','freeze','capacity')],'独立复测':[raw[0]]+[x for x in raw[1:] if x[0]=='E5'],
            '增量对照':delta,'发布复核':stable,'排除记录':failed}


def export(rows,root):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    folder=root/'reports';folder.mkdir(exist_ok=True)
    rows=sorted(rows,key=lambda x:(x['stage'],x['tokens'],x['follow'],x['round'],x['arm']))
    data=tables(rows)
    book=Workbook();book.remove(book.active)
    for name,table in data.items():
        with (folder/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:csv.writer(f).writerows(table)
        ws=book.create_sheet(name);ws.freeze_panes='C2';ws.sheet_view.showGridLines=False
        for row in table:ws.append(row)
        ws.auto_filter.ref=ws.dimensions
        for i,label in enumerate(table[0],1):
            ws.column_dimensions[get_column_letter(i)].width=max(60 if label=='排除原因' else 14,2*len(label)+3,24 if '编号' in label or '候选' in label else 0)
        for i,row in enumerate(ws.rows,1):
            ws.row_dimensions[i].height=24
            for j,cell in enumerate(row,1):
                cell.font=Font(name='Microsoft YaHei',bold=i==1,color='FFFFFF' if i==1 else '18324C')
                cell.fill=PatternFill('solid',fgColor='155571' if i==1 else ('EDF6FA' if i%2==0 else 'F7FAFC'))
                cell.alignment=Alignment(horizontal='center',vertical='center')
                if isinstance(cell.value,float):
                    percent=(name=='卸载对照' and j in (7,10,13)) or (name=='增量对照' and 11<=j<=16) or (name=='发布复核' and 5<=j<=7) or table[0][j-1].endswith('率')
                    cell.number_format='0.00%;[Red]-0.00%' if percent else '0.000' if name=='卸载对照' and j in (5,6,8,9) else '#,##0.00'
    book.save(folder/'KV矩阵.xlsx')
    charts([r for r in rows if valid(r)],folder)
    decision=['# 重点档位发布复核','', '单卡 910B4-1，Qwen3.6-35B-A3B W8A8，输出固定 1,024 token。以下结果限于共享主机、固定批次轮转，不代表持续并发上限。','']
    for k,c,compare,key,value,lo,hi,status in data['发布复核'][1:]:
        if status=='稳定改善候选':decision.append(f'- {k//1024}K C{c}，{compare}：{key} {value:.1%}（三轮范围 {lo:.1%} 至 {hi:.1%}）。')
    if len(decision)==4:decision.append('暂无通过三轮独立复测和质量复核的稳定改善数据。')
    (folder/'产品数据摘要.md').write_text('\n'.join(decision)+'\n',encoding='utf8')
    text=['# KV 卸载研发实测','', 'G：仅图；GM：图和 MTP2；GMS：图、MTP2 与分级卸载。正值表示改善。未测档不填零。','',
          '| 阶段 | 输入 | 会话数 | 并发 | 对照 | 首字缩短 | 回答缩短 | 吞吐提升 | 并发证据 |','|---|---:|---:|---:|---|---:|---:|---:|---|']
    for r in data['增量对照'][1:]:
        text.append(f'| {r[0]} {r[4]} {r[5]} R{r[8]} | {r[1]//1024}K | {r[2]} | {r[3]} | {r[9]} | {r[10]:.2%} | {r[12]:.2%} | {r[13]:.2%} | {r[-1]} |')
    for run,tokens,follow,arm,count,reason in data['排除记录'][1:]:
        text.append(f'\n排除 {tokens//1024}K C{follow} {arm}（{run}，错误 {count} 条）：{reason}。')
    text+=['','详见同目录 CSV。外部恢复包含主存和 SSD。显存为采样峰值；检索通过不能说明逐 token 无损。']
    (folder/'研发实测.md').write_text('\n'.join(text)+'\n',encoding='utf8')


def charts(rows,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'GM':'#25496D','GMS':'#008373'}
    primary=[x for x in rows if x['stage']=='E2']
    if primary:
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,field,label in zip(axes,['ttft','throughput'],['Time to first token (ms)','Follow-up tokens/s']):
            for arm,color in colors.items():
                selected=[x for x in primary if x['arm']==arm]
                ax.plot([x['tokens']//1024 for x in selected],[x[field] for x in selected],marker='o',color=color,label=arm)
            ax.set_xscale('log',base=2);ax.set_xticks([2**j for j in range(8)],[str(2**j)+'K' for j in range(8)])
            ax.set_title(label);ax.legend();ax.grid(alpha=.2)
        fig.savefig(folder/'长度与性能.png',dpi=160);plt.close(fig)
    perf=[x for x in pairs(rows) if x[0] in ('E1','E3') and x[9]=='GM → GMS']
    if perf:
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        for i,key in enumerate([10,12,13]):ax.bar([x+(i-1)*.24 for x in range(len(perf))],[100*r[key] for r in perf],.23,label=['TTFT','E2E','Tokens/s'][i])
        ax.set_xticks(range(len(perf)),[f'{r[1]//1024}K C{r[3]}' for r in perf]);ax.axhline(0,color='black',lw=.6);ax.set_ylabel('Improvement vs GM (%)');ax.legend()
        fig.savefig(folder/'并发收益.png',dpi=160);plt.close(fig)
    resources=[r for r in rows if r['arm']=='GMS' and r['stage'] in ('E1','E2','E3')]
    if resources:
        fig,axes=plt.subplots(2,1,figsize=(12,6),layout='constrained',sharex=True)
        for k in ('hbm','ram','disk_gib'):axes[0].plot([r[k] for r in resources],marker='o',label=k)
        axes[0].set_ylabel('Peak GiB');axes[0].legend();axes[1].bar(range(len(resources)),[r['external_kv_transfer'] for r in resources],color='#008373')
        axes[1].set_xticks(range(len(resources)),[f"{r['tokens']//1024}K\nC{r['follow']} N{r['sessions']}" for r in resources],fontsize=8);axes[1].set_ylabel('External tokens')
        fig.savefig(folder/'资源与恢复量.png',dpi=160);plt.close(fig)
