"""Offline publication figures. Run from any directory; --check never writes."""
import csv
import sys
from io import BytesIO
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
BLUE, GREEN, INK, RED = '#416198', '#007e71', '#152f4c', '#b6422e'
mpl.rcParams.update({'svg.hashsalt':'ascend-lab', 'font.family':'DejaVu Sans', 'font.size':12,
                     'text.color':INK, 'axes.labelcolor':INK, 'axes.edgecolor':'#cbd5df',
                     'xtick.color':INK, 'ytick.color':INK, 'axes.spines.top':False, 'axes.spines.right':False})


def read(name):
    with (ROOT/'benchmarks/results'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def publish(file, data):
    if '--check' in sys.argv:
        if file.read_bytes() != data:
            raise ValueError(f'Stale output: {file.name}')
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)


def save(fig, name, title, sub, arch=False):
    fig.text(.04,.93,title,weight='bold',size=19)
    fig.text(.04,.862,sub,color='#41576a',size=11)
    target = ROOT/'assets'/('architecture' if arch else 'benchmarks')/(name+'.svg')
    buf = BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None},facecolor='white')
    publish(target,buf.getvalue().replace(b' \n', b'\n'))
    if '--preview' in sys.argv:
        fig.savefig(ROOT.parent/(name+'.png'),dpi=90)
    plt.close(fig)


def panel(unit):
    fig, ax = plt.subplots(figsize=(11,4.8))
    fig.subplots_adjust(left=.105,right=.96,bottom=.14,top=.74)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e2e8ee')
    ax.set_ylabel(unit)
    return fig, ax


def bars(name,title,sub,labels,series,unit):
    fig,ax = panel(unit)
    for j,(key,values) in enumerate(series):
        rects = ax.bar([i+(j-.5)*.36 for i in range(len(labels))],values,.34,label=key,color=[BLUE,GREEN][j])
        ax.bar_label(rects,fmt='%.2f',padding=3,fontsize=11)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,ax.get_ylim()[1]*1.16)
    ax.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1),frameon=False,borderaxespad=0)
    save(fig,name,title,sub)


def summarize():
    rows = read('arm.csv')
    fields = ['首字 ms','首字 P95 ms','TPOT ms','回答 ms','续问 tok/s','整轮 tok/s','显存 GiB','主存 GiB','SSD GiB','外部恢复','重算','本地复用']
    result = []
    for k,c in [(2**i,4) for i in range(8)]+[(16,16),(64,8)]:
        pairs = []
        for r in ([0] if c==4 else [1,2,3]):
            pair = []
            for arm in ['GM','GMS']:
                row, = [x for x in rows if (int(x['输入']),int(x['并发']),int(x['轮次']),x['方案'])==(1024*k,c,r,arm)]
                n = {4:12,16:128,8:120}[c]
                assert int(row['样本数'])==n and int(row['会话数'])=={4:12,16:32,8:24}[c]
                assert row['阶段']==('E2' if c==4 else 'E5') and row['并发证据']=='True'
                assert sum(int(row[x]) for x in fields[-3:])==n*k*1024
                pair.append({x:float(row[x]) for x in fields})
            pairs.append(pair)
        out = {'K':k,'C':c,'rounds':len(pairs)}
        for field in fields:
            for j,arm in enumerate(['GM','GMS']):
                out[arm+' '+field] = median(p[j][field] for p in pairs)
            if field in fields[:6]:
                out[field+' Δ%'] = median(100*(b[field]/a[field]-1) for a,b in pairs)
        out['external %'] = out['GMS 外部恢复']*100/(n*k*1024)
        result.append(out)
    assert len(rows)==28
    from io import StringIO
    buf = StringIO()
    writer = csv.DictWriter(buf,fieldnames=result[0],lineterminator='\n')
    writer.writeheader()
    for row in result:
        writer.writerow({key:round(v,4) for key,v in row.items()})
    publish(ROOT/'benchmarks/results/summary.csv',buf.getvalue().encode())
    return result[:8],result[8:]


def charts():
    screen,high = summarize()
    for name,title,field,unit,scale in [('length-rate','Follow-up throughput','续问 tok/s','Output tokens / s',1),
                                        ('length-ttft','Time to first token','首字 ms','Mean TTFT (s)',1000)]:
        fig,ax = panel(unit)
        for arm,color in [('GM',BLUE),('GMS',GREEN)]:
            ax.plot(range(8),[r[arm+' '+field]/scale for r in screen],'-o',lw=2.6,color=color,label=arm)
        ax.set_xticks(range(8),[str(r['K'])+'K' for r in screen])
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False,loc='lower right',bbox_to_anchor=(1,1),ncol=2,borderaxespad=0)
        save(fig,name,title+' by context length','ARM 910B4-1   /   12 histories, C4, single run   /   GM: Graph + MTP2     GMS: GM + tiered KV')
    sub='ARM 910B4-1   /   32 and 24 histories respectively   /   Three runs, median   /   Token checks failed'
    labels=['16K   C16','64K   C8']
    bars('rate','Follow-up throughput under cache pressure',sub,labels,
         [(a,[r[a+' 续问 tok/s'] for r in high]) for a in ('GM','GMS')],'Output tokens / s')
    bars('capacity','Peak usage by storage tier',sub,[f'{k}K {s}' for k in [16,64] for s in ['HBM','RAM','SSD']],
         [(a,[r[a+' '+f+' GiB'] for r in high for f in ['显存','主存','SSD']]) for a in ('GM','GMS')],'GiB')
    fig,ax=panel('Share of input (%)')
    x=['16K C16 · GM','16K C16 · GMS','64K C8 · GM','64K C8 · GMS']
    pct=[v for r in high for v in (0,r['external %'])]
    ax.bar(x,[100-v for v in pct],.55,color=BLUE,label='Recomputed')
    ax.bar(x,pct,.55,bottom=[100-v for v in pct],color=GREEN,label='External')
    for i,v in enumerate(pct):
        ax.text(i,50,f'{v:.2f}% external' if v else '100% recomputed',ha='center',color='white',fontsize=10)
    ax.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1,1),borderaxespad=0)
    save(fig,'sources','Where follow-up tokens came from',sub)
    fig,ax=panel('GMS vs GM (%)')
    for j,r in enumerate(high):
        values=[r[f+' Δ%'] for f in ('首字 ms','TPOT ms','回答 ms','续问 tok/s','整轮 tok/s')]
        rects=ax.bar([i+(j-.5)*.38 for i in range(5)],values,.36,color=[BLUE,GREEN][j],label=labels[j])
        ax.bar_label(rects,fmt='%+.1f',padding=3,fontsize=10)
    ax.axhline(0,color=INK,lw=1)
    ax.set_ylim(-115,195)
    ax.set_xticks(range(5),['TTFT','TPOT','E2E','Follow-up','Full cycle'])
    ax.legend(frameon=False,loc='upper left')
    save(fig,'delta','Paired changes: latency and throughput','ARM   /   Median of three paired changes   /   Lower latency and higher throughput are better')
    moe=read('moe.csv')
    bars('paging','MoE paging: the baseline matters','910B4-1   /   Report extracts   /   Different workloads: compare only within each pair',
         ['C4 decode\nvs host sync','C8 end-to-end\nvs resident','C8 decode\nvs resident'],
         [(a,[float(r[f]) for r in moe]) for a,f in [('Local comparator','baseline_tok_s'),('Graph paging','paged_tok_s')]],'Output tokens / s')


def architecture():
    fig=plt.figure(figsize=(11,5.8))
    ax=fig.add_axes([0,0,1,1],xlim=(0,11),ylim=(0,6))
    ax.axis('off')
    def box(x,y,text,col=BLUE):
        ax.add_patch(FancyBboxPatch((x-1.11,y-.39),2.22,.78,boxstyle='round,pad=0.04,rounding_size=.08',fc=col,ec='none'))
        ax.text(x,y,text,ha='center',va='center',color='white',size=11)
    def arrow(x,y,u,v):
        ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.6,color=INK))
    for i,t in enumerate(['Request','vLLM-Ascend\nScheduler','Prefix cache\nNPU HBM','AscendStore\nConnector']):
        box(1.45+2.7*i,4.25,t,GREEN if i==3 else BLUE)
        if i: arrow(2.62+2.7*(i-1),4.25,2.97+2.7*(i-1),4.25)
    box(9.55,2.55,'Mooncake\nHost DRAM',GREEN)
    box(9.55,.85,'NVMe SSD\nEvicted blocks',GREEN)
    box(6.85,2.55,'Restore to HBM\nKV + GDN state',GREEN)
    box(4.15,2.55,'Remaining prefill')
    box(1.45,2.55,'ACL Graph replay\nMTP2 decode')
    arrow(9.55,3.8,9.55,3.02)
    arrow(9.25,2.1,9.25,1.3)
    arrow(9.85,1.3,9.85,2.1)
    for x in [8.38,5.68,2.98]: arrow(x,2.55,x-.35,2.55)
    arrow(4.15,3.8,4.15,3.02)
    ax.text(4.3,3.35,'No external load',size=10)
    ax.text(.32,1.06,'Lookup: local prefix first, then external complete blocks.',weight='bold',size=12)
    ax.text(.32,.57,'Logical flow only. External hits can come from DRAM or SSD.',size=11)
    save(fig,'kv','Tiered KV reuse on Ascend','GM: device prefix cache and decode path   /   GMS: additional lookup and restore path',True)


if __name__=='__main__':
    charts()
    architecture()
