"""Read Ascend profiler trace/CSV and retain raw tags with actual time intervals."""
import argparse
import bisect
import csv
from decimal import Decimal
import json
import pathlib
import statistics

parser=argparse.ArgumentParser()
parser.add_argument('trace_root',type=pathlib.Path)
parser.add_argument('output',type=pathlib.Path)
args=parser.parse_args()
assert not args.output.exists()
files=sorted(p for p in args.trace_root.rglob('*') if p.is_file())
traces=[p for p in files if p.name=='trace_view.json']
assert traces,'profiling produced no trace_view.json'
tags={}
kernel={}
by_phase={}
for trace in traces:
    obj=json.loads(trace.read_bytes())
    strata_spans=[]
    for event in obj.get('traceEvents',[]) if isinstance(obj,dict) else obj:
        name=str(event.get('name',''));duration=event.get('dur')
        if event.get('ph')!='X' or not isinstance(duration,(int,float)):continue
        if name.startswith('strata::'):
            tags.setdefault(name,[]).append(duration)
            if isinstance(event.get('ts'),(int,float,str)):
                strata_spans.append((event['pid'],event['tid'],Decimal(str(event['ts'])),duration,name))
        elif 'groupedmatmul' in name.lower().replace('_','') or 'memcpy' in name.lower():
            kernel.setdefault(name,[]).append(duration)
    spans_by_thread={}
    for pid,tid,ts,duration,name in strata_spans:
        if name in ('strata::prefill','strata::decode'):
            spans_by_thread.setdefault((pid,tid),[]).append((ts,ts+Decimal(str(duration)),name))
    starts={}
    for thread,spans in spans_by_thread.items():
        spans.sort()
        starts[thread]=[span[0] for span in spans]
    for pid,tid,ts,duration,name in strata_spans:
        thread=(pid,tid)
        if thread not in starts or name in ('strata::prefill','strata::decode'):continue
        index=bisect.bisect_right(starts[thread],ts)-1
        if index>=0:
            _,end,phase=spans_by_thread[thread][index]
            if ts+Decimal(str(duration))<=end+Decimal('0.01'):
                by_phase.setdefault(phase,{}).setdefault(name,[]).append(duration)


def stats(rows):
    return {name:{'calls':len(durations),'median_us':statistics.median(durations),'sum_us_including_overlap':sum(durations)}
            for name,durations in sorted(rows.items())}


summaries={}
device_gmm={}
for path in files:
    if path.name in ('kernel_details.csv','op_statistic.csv','op_summary.csv','PipeUtilization.csv'):
        with path.open(encoding='utf-8-sig',newline='') as stream:
            table=csv.reader(stream);head=next(table,[])
            summaries[str(path.relative_to(args.trace_root))]={'headers':head,'rows':sum(1 for _ in table)}
    if path.name=='kernel_details.csv':
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                name=row['Name']
                if 'groupedmatmul' not in name.lower().replace('_',''):continue
                values=device_gmm.setdefault(name,{})
                for field in ('Duration(us)','aic_mac_ratio','aic_mte2_ratio','aiv_mte2_ratio'):
                    try:value=float(row[field])
                    except (ValueError,TypeError):continue
                    values.setdefault(field,[]).append(value)

stage_stats=stats(tags)
stage_inner=stage_stats.get('strata::host_slot_stage',{}).get('sum_us_including_overlap',0)
slot_copy=stage_stats.get('strata::slot_h2d',{}).get('sum_us_including_overlap',0)
assert stage_inner >= slot_copy
record={'trace_files':[str(p.relative_to(args.trace_root)) for p in traces],
        'all_files':[str(p.relative_to(args.trace_root)) for p in files], 'cpu_stage_tags':stage_stats,
        'cpu_stage_tags_by_phase':{phase:stats(values) for phase,values in by_phase.items()},
        'host_slot_stage_excluding_child_copy_us':stage_inner-slot_copy,
        'observed_memcpy_gmm_kernel_tags':stats(kernel),'csv_headers_rows':summaries,
        'device_grouped_matmuls':{name:{field:{'samples':len(values),'median':statistics.median(values),
                                             'sum':sum(values)} for field,values in row.items()}
                                   for name,row in device_gmm.items()},
        'profiler_metrics':'Level1 + PipeUtilization configured; verify exported columns',
        'durations_may_overlap':True,'not_formal_benchmark':True}
args.output.write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps({'trace_files':len(traces),'stage_tags':list(tags),'csvs':list(summaries)}))
