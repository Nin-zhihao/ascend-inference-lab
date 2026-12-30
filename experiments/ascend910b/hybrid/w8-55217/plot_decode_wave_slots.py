"""Plot measured route-replay payload against the physical expert capacity of the same slot plan."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(root):
    data=json.loads((root/'slot-replay.json').read_bytes())['workloads']
    fig,ax=plt.subplots(figsize=(7.6,4.6)); colors=['#007969','#9d452d']
    for c,color in zip((8,16),colors):
        rows=sorted(data[f'heldout-c{c}'].items(),key=lambda t:int(t[0]));x=[v['expert_table_GiB'] for _,v in rows];y=[v['mean_MiB_per_decode_step'] for _,v in rows]
        ax.plot(x,y,marker='o',lw=2,color=color,label=f'C{c}');
        for (k,v),a,b in zip(rows,x,y):
            if c==16:ax.annotate(f'{k} slots',(a,b),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8,color=color)
    ax.set_ylabel('Six-field payload per decode step (MiB)');ax.set_xlabel('Expert slot tables across 40 layers (GiB)');ax.set_ylim(bottom=0,top=3450);ax.grid(axis='y',alpha=.25);ax.spines[['right','top']].set_visible(False);ax.legend(frameon=False)
    fig.suptitle('W8 paging on held-out Qwen3.6-35B routes',x=.12,y=.96,ha='left',fontsize=15)
    fig.text(.12,.026,'72 decode steps per concurrency. Route replay only; HBM excludes KV, graph and runtime allocations.',fontsize=8,color='#44505e');fig.tight_layout(rect=(0,.06,1,.92));fig.savefig(root/'slot-replay.png',dpi=165);plt.close(fig)

if __name__=='__main__':main(Path(sys.argv[1]))
