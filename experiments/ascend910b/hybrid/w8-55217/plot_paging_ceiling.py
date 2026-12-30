"""Plot the gap between practical victims and ideal demand admissions on fixed traces."""
from pathlib import Path
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    vs=json.loads((root/'result.json').read_bytes())['by_workload'];fit=json.loads((root/'heldout.json').read_bytes());fig,ax=plt.subplots(figsize=(7.1,3.8));labels=('LRU','History-based','Farthest future');colors=('#4c596b','#00836f','#b7c3cd')
    for i,c in enumerate((8,16)):
        name=f'heldout-c{c}';r=vs[name];keys=fit['counts'][name];vals=[r['lru_GiB'],keys[fit['rule']]*3164160/2**30,r['ideal_GiB']]
        for j,(label,val,col) in enumerate(zip(labels,vals,colors)):
            y=(1-i)*4-j;ax.barh(y,val,height=.72,color=col,label=label if i==0 else None);ax.text(val+.3,y,f'{val:.2f}',va='center',fontsize=9)
    ax.set_yticks([3,-1],['C8','C16']);ax.set_xlim(0,30);ax.set_xlabel('Logical weight admissions (GiB), 72 decode steps');ax.set_title('Frozen 6,400-slot plan | held-out routes',loc='left');ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.legend(loc='lower center',bbox_to_anchor=(.5,-.4),ncol=3,frameon=False);fig.tight_layout();fig.savefig(root/'miss-bytes.png',dpi=180,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main(Path(sys.argv[1]))
