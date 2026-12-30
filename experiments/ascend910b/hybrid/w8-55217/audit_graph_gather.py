"""Attribute a captured synchronized graph replay on its real Ascend compute stream."""
import argparse, hashlib, json
from decimal import Decimal as D
from pathlib import Path


def load(root):
    trace = root/'trace-export.json'; samples = root/'c8.jsonl'
    events = json.loads(trace.read_text(), parse_float=D)
    hw, = [e['pid'] for e in events if e['ph']=='M' and e['name']=='process_name' and e['args'].get('name')=='Ascend Hardware']
    observed = [e for line in samples.read_text().splitlines() if (e:=json.loads(line)).get('event')=='profile']
    assert [e['phase'] for e in observed]==['miss','hit','mixed']
    rows = []
    for phase in observed:
        name = phase['phase']; misses = phase['miss']
        mark, = [e for e in events if e['ph']=='X' and e['name']=='paged_w8_'+name]; start=D(mark['ts']); end=start+D(mark['dur'])
        kernels=sorted((e for e in events if e['ph']=='X' and e['pid']==hw and start <= D(e['ts']) < end),key=lambda e:D(e['ts']))
        decision, = [e for e in kernels if e['name'].startswith('fast_decide_')]; stream=decision['tid']
        work=[e for e in kernels if e['tid']==stream and not e['name'].startswith('NOTIFY_')]
        assert len(work)==13 and work[0]==decision and 'FinalizeRouting' in work[-1]['name']
        copies=work[1:7]; compute=work[7:];assert all(k['name'].startswith('_rows_') for k in copies) and sum('GroupedMatmul' in k['name'] for k in compute)==2
        for a,b in zip(work,work[1:]):assert D(a['ts'])+D(a['dur'])<=D(b['ts'])+D('0.002')
        span=D(work[-1]['ts'])+D(work[-1]['dur'])-D(work[0]['ts']);elapsed=D(mark['dur']); transfer=sum(e['dur'] for e in copies); weights=copies[0]['dur']+copies[3]['dur']; native=sum(e['dur'] for e in compute); logical=misses*3164160
        rows.append(dict(phase=name,misses=misses,logical_weight_and_metadata_bytes=logical,host_region_us=float(elapsed),stream_span_us=float(span),decision_us=float(decision['dur']),six_gathers_us=float(transfer),w13_and_w2_gathers_us=float(weights),native_ops_us=float(native),stream_interkernel_gap_us=float(span-native-transfer-decision['dur']),outside_stream_span_us=float(elapsed-span),logical_GB_s_per_gather_interval=float(logical/transfer/1000) if misses else None))
    return dict(boundary='One captured replay per phase, not a latency distribution. Stream 46 notify-wait overlaps the compute stream and is not added. Logical row bytes are not bus traffic counters.',input_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (trace,samples)},rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(load(a.root),indent=2))
