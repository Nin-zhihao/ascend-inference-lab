"""Summarize measured, equal-entry-residency service-path replay (four P cores)."""
import argparse
import json
from pathlib import Path
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);args=p.parse_args();root=args.run
    rows=[json.loads(path.read_bytes()) for path in sorted((root/'measurements').glob('*.json'))]
    assert len(rows)==len({r['fixture_sha'] for r in rows})==60
    policy=json.loads((root/'frozen/heldout.json').read_bytes());scored={r['fixture'] for r in policy['heldout']}
    assert scored=={r['fixture_sha'] for r in rows if r['split']=='heldout'}
    for r in rows:
        assert r['observed_workers']==4 and len(r['cpus'])==4 and set(r['samples_us'])=={'PP','HH','PH','HP'}
        for k,values in r['samples_us'].items():assert len(values)==100 and all(v>0 for v in values) and statistics.median(values)==r['p50_us'][k]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained');stats={}
    for c,ax in zip((8,16),axes):
        for split,color,marker in [('tune','#8999a3','x'),('heldout','#006b66','o')]:
            v=[r for r in rows if r['rows']==c and r['split']==split];assert len(v)==15
            factors=[r['p50_us']['PP']/r['p50_us']['HH'] for r in v]
            stats[f'{split}-C{c}']=dict(fixtures=len(v),hybrid_wins=sum(x>1 for x in factors),unique_cold_range=[min(r['unique_cold'] for r in v),max(r['unique_cold'] for r in v)],ratio_of_summed_p50=sum(r['p50_us']['PP'] for r in v)/sum(r['p50_us']['HH'] for r in v),median_paired_speedup=statistics.median(factors),range=[min(factors),max(factors)])
            ax.scatter([r['unique_cold'] for r in v],factors,label=split,marker=marker,color=color,alpha=.84)
        ax.axhline(1,ls='--',color='#555555',lw=1);ax.set_title(f'C{c} decode');ax.set_xlabel('Unique cold experts in step');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Sync paging P50 / hybrid P50');axes[0].legend(frameon=False);fig.suptitle('W8 layer replay · 4 P cores · 128 initial resident experts')
    fig.savefig(root/'service-crossover.png',dpi=180);plt.close(fig)
    (root/'mechanism.json').write_text(json.dumps(dict(groups=stats,heldout_scheduler=policy['combined'],measurement_count=len(rows)*4*100,scope='Packaged sync mmap paging vs packaged fixed H1 with same initial slots. Ratios above 1 favour hybrid. Per-layer, warm weights and fixed route. No service throughput or automatic speedup implied.'),indent=2))


if __name__=='__main__':main()
