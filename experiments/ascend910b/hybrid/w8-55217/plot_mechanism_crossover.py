"""Plot all paired layer fixtures. A lack of sampled H wins is not an extrapolated threshold."""
import argparse,json,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();rows=json.loads((a.run/'costs.json').read_text());assert len(rows)==60 and len({r['fixture_sha'] for r in rows})==60 and all(r['both_verified'] for r in rows);fig,axes=plt.subplots(1,2,figsize=(10,4.7),sharey=True);fig.subplots_adjust(left=.08,right=.985,bottom=.24,top=.81,wspace=.07)
    for ax,c in zip(axes,(8,16)):
        for split,color,marker in [('tune','#878d9b','o'),('heldout','#00758b','D')]:
            v=[r for r in rows if r['rows']==c and r['split']==split];assert len(v)==15;ax.scatter([r['unique_cold'] for r in v],[r['hybrid_us']/r['page_us'] for r in v],s=[15+r['cold_routes']*.65 for r in v],color=color,marker=marker,edgecolor='white',linewidth=.65,alpha=.86,label=split)
        ax.axhline(1,color='#333',linestyle='--',linewidth=1);ax.set_ylim(.6,5.25);ax.set_xlim(0,26);ax.set_xticks([1,5,10,15,20,25]);ax.set_title(f'C{c}',loc='left',fontweight='bold',fontsize=12);ax.set_xlabel('Unique cold experts in the layer');ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    axes[0].set_ylabel('Hybrid latency / paging latency (P50)');axes[0].legend(loc='upper left',frameon=False,fontsize=9);fig.suptitle('Where does CPU offload beat weight paging?',x=.08,ha='left',fontweight='bold',fontsize=17);fig.text(.08,.07,'Below 1: hybrid wins. Marker area scales with cold routes. Each point: median of 100 timed repeats per arm.',fontsize=9);fig.text(.08,.028,'Qwen W8 layer replay, 910B4-1. Hybrid: one P core + NPU hot graph; paging: pinned H2D + eager GMM. Not service throughput.',fontsize=8,color='#465062');fig.savefig(a.out/'mechanism-crossover.png',dpi=180);fig.savefig(a.out/'mechanism-crossover.svg');plt.close(fig)
if __name__=='__main__':main()
