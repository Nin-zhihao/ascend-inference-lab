"""Render calibrated C8/C16 H1 timelines from original CPU intervals and hardware traces."""
import gzip
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from joint_h_timeline import analyze, merged


def render(root):
    with tarfile.open(root/'raw.tar.gz') as archive:
        def read(path): return archive.extractfile(f'{root.name}/{path}').read()
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout='constrained', gridspec_kw={'width_ratios':[1.75,1]})
        stats = []
        for row, c in enumerate((8,16)):
            folder=f'trace-c{c}-H1'; raw=gzip.decompress(read(folder+'/trace.json.gz')); head=json.loads(read(folder+'/summary.json')); cpu=json.loads(read(folder+'/cpu.json'))
            assert hashlib.sha256(raw).hexdigest()==head['trace_sha256']
            s=analyze(json.loads(raw),cpu['events'],cpu['anchor_ns'],'H1')
            def spans(kind):return [(e['start_ns']/1000,e['end_ns']/1000) for e in cpu['events'] if e['kind']==kind]
            run,=spans('cpu_run'); origin=run[0]
            gmm=[(e['start_us'],e['end_us']) for e in s['device_events'] if 'GroupedMatmul' in e['name']];assert len(gmm)==2
            workers=sorted({e['tid'] for e in cpu['events'] if e['kind']=='vnni'});assert len(workers)==4
            projections=[[(e['start_ns']/1000,e['end_ns']/1000) for e in cpu['events'] if e['kind']=='vnni' and e['tid']==tid] for tid in workers]
            first=min(a for pr in projections for a,_ in pr);last=max(b for _,b in gmm)
            lanes=[('CPU cold job',[run],'#85929e'),('Caller waiting',spans('consumer_future_wait'),'#e29a4b'),('Hot NPU GMM',gmm,'#006d77')]+[(f'VNNI worker {i+1}',p,'#3758a5') for i,p in enumerate(projections)]
            for j,ax in enumerate(axes[row]):
                for i,(label,items,color) in enumerate(lanes):
                    ax.broken_barh([((a-origin)/1000,(b-a)/1000) for a,b in merged(items)],(i-.3,.6),facecolors=color)
                ax.set_yticks(range(len(lanes)),[l[0] for l in lanes] if not j else []); ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
                end=run[1] if not j else max(first,last)+180
                ax.set_xlim(0 if not j else (gmm[0][0]-origin-140)/1000,(end-origin+60)/1000);ax.xaxis.set_major_locator(MaxNLocator(6));ax.set_xlabel('ms from CPU cold job entry');ax.set_title(f'C{c} · '+('full cold job' if not j else 'first integer projection'),loc='left')
            stats.append(dict(c=c,fixture=head['fixture'],last_gmm_end_after_cpu_start_us=last-origin,first_vnni_after_cpu_start_us=first-origin,first_vnni_minus_last_gmm_us=first-last,hot_gmm_union_us=s['npu_gmm_union_us'],cpu_run_us=s['cpu_cold_envelope_us'],hot_gmm_over_cold_job_percent=100*s['npu_gmm_union_us']/s['cpu_cold_envelope_us'],vnni_gmm_intersection_us=s['integer_gmm_overlap_us']))
        fig.suptitle('Calibrated H1 on Ascend 910B4-1 · W8, layer 0, one profiled call per batch size',fontsize=14)
        fig.savefig(root/'h1-timeline.png',dpi=160);plt.close(fig)
        (root/'h1-alignment.json').write_text(json.dumps(dict(rows=stats,scope='CPU and NPU clocks checked with the existing entry/exit brackets. Per-mode samples are independent; active hot GMM time excludes other NPU work. No DMA or unprofiled latency is inferred.'),indent=2)+'\n')


if __name__=='__main__':render(Path(sys.argv[1]))
