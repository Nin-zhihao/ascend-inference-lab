"""Audit H1 split graph and the real cross-device tensor copies, separately from timing trials."""
import gzip, hashlib, json, math, statistics, sys
from pathlib import Path


def audit(p):
    read=lambda f:json.loads(f.read_bytes());summary=read(p/'summary.json'); rows=[json.loads(l) for l in (p/'raw.jsonl').read_bytes().splitlines()];assert len(rows)==6 and (p/'exit').read_text().strip()=='0';out={}
    for r in rows:
        assert r['split']=='tune' and r['layer']==0
        for mode,vs in r['raw_us'].items():
            assert len(vs)==100 and all(math.isfinite(x) and x>0 for x in vs) and r['p50_us'][mode]==statistics.median(vs)
    for c in (8,16):
        jobs=[r for r in rows if r['rows']==c];assert len(jobs)==3 and summary['graphs'][str(c)]['replays']==330
        sums={k:sum(r['p50_us'][k] for r in jobs) for k in ('compact','fixed','graph')}
        q=p/f'h1-transfer-c{c}';m=read(q/'copies.json');cpu=read(q/'cpu-stages.json');raw=gzip.decompress((q/'trace.json.gz').read_bytes());assert m['fixture']==jobs[0]['fixture_sha'] and hashlib.sha256(raw).hexdigest()==m['trace_sha'];doc=json.loads(raw);ev=doc if isinstance(doc,list) else doc['traceEvents']
        expected=[('d2h',c*8*4),('d2h',c*2048*2),('h2d',c*8*2048*4)];assert [(x['direction'],x['source_bytes']) for x in m['copies']]==expected
        for x in m['copies']:
            marker,=[e for e in ev if e.get('ph')=='X' and e['name']==x['label']];assert float(marker['dur'])==x['host_marker_us']
        stages=cpu['stages'];entry,=[e['start_ns'] for e in stages if e['stage']=='run'];quant,=[e for e in stages if e['stage']=='input_quant'];first=min(e['start_ns'] for e in stages if e['stage']=='fn');queue=cpu['queue'];assert len(queue)==jobs[0]['unique_cold'] and sum(e['stage']=='fn' for e in stages)==2*len(queue)
        out[c]=dict(graph_over_compact=sums['compact']/sums['graph'],graph_over_fixed=sums['fixed']/sums['graph'],per_fixture_graph_over_compact=[r['p50_us']['compact']/r['p50_us']['graph'] for r in jobs],graphs=summary['graphs'][str(c)],fixture=m['fixture'],copies=m['copies'],input_quant_us=(quant['end_ns']-quant['start_ns'])/1000,first_enqueue_us=(queue[0]['enqueue_ns']-entry)/1000,first_vnni_us=(first-entry)/1000,worker_queue_delays_us=[(e['begin_ns']-e['enqueue_ns'])/1000 for e in queue],trace_sha=m['trace_sha'])
    return dict(rows=out,allocator_delta_bytes=summary['allocator_bytes_after']-summary['allocator_bytes_before_warmup'],scope='Each speed is the ratio of sums of three uninstrumented per-route medians. Profiler samples are separate, one fixture per batch size. Cross-device bytes are actual aten source tensors; durations are host-call markers including runtime waits, not device DMA cycles.')

if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
