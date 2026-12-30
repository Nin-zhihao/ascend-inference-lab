"""Recompute H0-H3 service-layer comparisons and overlap using the downloaded device trace archive."""
import gzip
import hashlib
import json
import math
import statistics
import sys
import tarfile
from pathlib import Path
from joint_h_timeline import analyze, duration, overlap


def audit(folder):
    with tarfile.open(folder/'raw.tar.gz') as ar:
        def read(name): return ar.extractfile(f'{folder.name}/{name}').read()
        assert read('exit').strip() == b'0'
        main = [json.loads(x) for x in read('pairs.jsonl').splitlines()]
        compact = [json.loads(x) for x in read('h3-pairs.jsonl').splitlines()]
        assert len(main)==len(compact)==6 and len({r['fixture_sha'] for r in main})==6
        for a,b in zip(main,compact,strict=True):
            assert a['fixture_sha']==b['fixture_sha'] and a['split']==b['split']=='tune'
            for row,key in [(a,'timing_us'),(b,'raw_us')]:
                for mode,vals in row[key].items():
                    assert len(vals)==100 and all(math.isfinite(v) and v>0 for v in vals)
                    assert statistics.median(vals)==row['p50_us'][mode]
                    assert math.isclose(statistics.quantiles(vals,n=100,method='inclusive')[94],row['p95_us'][mode])
        results={}
        for c in (8,16):
            rows=[r for r in main if r['rows']==c]; aux=[r for r in compact if r['rows']==c];assert len(rows)==len(aux)==3
            def speed(records,base,other):return sum(r['p50_us'][base] for r in records)/sum(r['p50_us'][other] for r in records)
            traces={}
            for mode in ('H0','H1','H2'):
                path=f'trace-c{c}-{mode}'; header=json.loads(read(path+'/summary.json'));cpu=json.loads(read(path+'/cpu.json'));trace=gzip.decompress(read(path+'/trace.json.gz'))
                assert hashlib.sha256(trace).hexdigest()==header['trace_sha256'] and header['fixture']==rows[0]['fixture_sha']
                s=analyze(json.loads(trace),cpu['events'],cpu['anchor_ns'],mode)
                for k in ('cpu_integer_projection_union_us','npu_gmm_union_us','integer_gmm_overlap_us','consumer_future_result_us'):
                    assert header[k]==s[k]
                runs=[(e['start_ns']/1000,e['end_ns']/1000) for e in cpu['events'] if e['kind']=='cpu_run']; waits=[(e['start_ns']/1000,e['end_ns']/1000) for e in cpu['events'] if e['kind']=='consumer_future_wait']
                boundaries = [r for r in s['device_events'] if 'MoeFinalize' in r['name']]; assert boundaries
                traces[mode]=dict(cpu_run_us=duration(runs),integer_projection_us=s['cpu_integer_projection_union_us'],hot_gmm_us=s['npu_gmm_union_us'],cpu_run_gmm_overlap_us=s['whole_cold_envelope_gmm_overlap_us'],integer_gmm_overlap_us=s['integer_gmm_overlap_us'],caller_future_result_us=duration(waits),caller_future_overlaps_cpu_run_us=overlap(waits,runs),last_native_finalize_us=boundaries[-1]['end_us']-boundaries[-1]['start_us'],dma_tasks_seen=sum(v['tasks'] for v in s['dma_by_direction'].values()),trace_sha=header['trace_sha256'])
            results[c]=dict(fixtures=[r['fixture_sha'] for r in rows],cold_routes=[r['cold_routes'] for r in rows],unique_cold=[r['unique_cold'] for r in rows],H1_vs_H0=speed(rows,'H0','H1'),H2_vs_H1=speed(rows,'H1','H2'),H3_vs_H1=speed(aux,'H1','H3'),H1_return_bytes=rows[0]['expected_return_bytes']['H1'],H2_return_range_bytes=[min(r['expected_return_bytes']['H2'] for r in rows),max(r['expected_return_bytes']['H2'] for r in rows)],H3_return_bytes=aux[0]['return_bytes']['H3'],H3_within_tolerance=all(r['h3_vs_native_order']['within_1e_2'] for r in aux),H3_max_abs=max(r['h3_vs_native_order']['max_abs'] for r in aux),traces=traces)
        return dict(archive_sha256=hashlib.sha256((folder/'raw.tar.gz').read_bytes()).hexdigest(),rows=results,scope='Layer zero, fixed four P cores, calibrated W8. Ratios of summed per-fixture unprofiled medians. H3 has its own paired H1. Single profiled execution per concurrency and mode only. Transfer payloads predicted from tensors; no DMA tasks exported in this capture, DMA durations unavailable. H0 caller Future.result includes waiting for inner CPU-pool work. Do not add nested intervals.')


if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
