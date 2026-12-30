from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 参数顺序为原生、主存、基础 SSD、新版关和开。数据来自 analyze.py。
def chart(results,arms):
    samples=[results[k]['128'] for k in arms]
    labels=['原生','主存','基础 SSD','新版关','新版开']
    colors=['#54687a','#758faa','#167976','#317ba1','#ba652f']
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,3,figsize=(13.6,9.6))
    fig.subplots_adjust(left=.075,right=.975,bottom=.075,top=.865,hspace=.49,wspace=.40)
    fig.text(.025,.947,'910B4-1   |   12 条会话轮转，客户端并发 4',fontsize=20,weight='bold',color='#183247')
    fig.text(.025,.906,'每条续问输入 8,576 token，输出 128 token。时间取续问平均值，吞吐含两轮之间的 12 秒等待。',fontsize=11,color='#405567')
    fields=[('首字延迟 · 毫秒',lambda r:r['follow']['ttft'],0),('每个输出 token · 毫秒',lambda r:r['follow']['tpot'],2),('回答耗时 · 秒',lambda r:r['follow']['e2e']/1000,2),('整轮吞吐 · token/s',lambda r:r['tok_s'],2),('外部恢复 · 千 token',lambda r:r['follow']['source']['external_kv_transfer']/1000,2),('续问排队 · 毫秒',lambda r:r['follow']['queue_ms'],0),('整卡显存峰值 · GiB',lambda r:r['hbm_mib']/1024,2),('容器内存峰值 · GiB',lambda r:r['ram_gib'],2),('续问物理读取 · MiB',lambda r:r['read_mib'],0)]
    for ax,(title,fn,places) in zip(axes.flat,fields):
        values=[fn(row) for row in samples]
        bars=ax.barh(labels,values,color=colors,height=.64)
        ax.invert_yaxis();ax.set_xlim(0,max(values)*1.27);ax.set_title(title,loc='left',weight='bold',color='#183247',fontsize=12)
        ax.bar_label(bars,fmt='%.'+str(places)+'f',padding=4,fontsize=9)
        ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=9);ax.xaxis.set_major_locator(MaxNLocator(4));ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2)
    fig.text(.025,.018,'内存为计时窗口内的容器总量，含文件页缓存。物理读取取容器块设备计数。各组条件与写入失败情况见报告。',fontsize=10,color='#405567')
    fig.savefig('comparison.png',dpi=145)

if __name__=='__main__':
    if len(sys.argv)!=6:raise SystemExit('请依次指定五个实验目录名')
    chart(json.loads(Path('summary.json').read_text(encoding='utf8')),sys.argv[1:])
