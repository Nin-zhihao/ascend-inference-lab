"""Attribute decoder page-in by hardware scheduler order, independent of host annotation boundaries."""
import collections,gzip,hashlib,json,statistics,sys
from pathlib import Path

FIELDS=('w13_weight','w13_scale','w13_offset','w2_weight','w2_scale','w2_offset')


def report(trace,plan):
    raw=plan.read_bytes();assert hashlib.sha256(raw).hexdigest()=='5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f';slots=json.loads(raw)['slots'];L=len(slots);assert L==40 and slots[:4]==[256]*4
    data=json.loads(gzip.decompress(trace.read_bytes()));events=data if isinstance(data,list) else data['traceEvents'];pid,=[e['pid'] for e in events if e.get('ph')=='M' and e.get('name')=='process_name' and e['args'].get('name')=='Ascend Hardware'];thread,={e['tid'] for e in events if e['pid']==pid and e.get('ph')=='X' and e['name']=='fast_decide'}
    hw=sorted((e for e in events if e['pid']==pid and e['tid']==thread and e.get('ph')=='X'),key=lambda e:float(e['ts']));gates=[i for i,e in enumerate(hw) if e['name']=='MoeGatingTopKSoftmax'];assert len(gates)==9*L
    rows=[];duration=lambda e:float(e['dur'])
    for i,start in enumerate(gates):
        l=i%L;step=i//L;segment=hw[start:gates[i+1] if i+1<len(gates) else len(hw)]; ds=[j for j,v in enumerate(segment) if v['name']=='fast_decide'];paged=step>0 and slots[l]<256
        assert len(ds)==int(paged),(step,l);assert sum(e['name']=='_rows' for e in segment)==6*int(paged)
        if not paged:continue
        first=ds[0];end=next(j for j in range(first,len(segment)) if segment[j]['name']=='MoeFinalizeRoutingV2');kernel=segment[first:end+1];names=[e['name'] for e in kernel];assert len(kernel)==13 and names[1:7]==['_rows']*6 and 'MoeInitRouting' in names[7] and all('GroupedMatmul' in names[j] for j in (8,10)) and 'Swiglu' in names[9] and 'Cast' in names[11]
        # Duration sums on a single lane are disjoint. Compute span from timestamp differences.
        base=float(kernel[0]['ts']);wall=float(kernel[-1]['ts'])-base+duration(kernel[-1]);parts={f:duration(e) for f,e in zip(FIELDS,kernel[1:7])};gap=wall-sum(map(duration,kernel));assert gap>-.1
        rows.append(dict(step=step,layer=l,k=slots[l],decision_us=duration(kernel[0]),field_us=parts,native_us=sum(map(duration,kernel[7:])),inter_kernel_gap_us=gap,span_us=wall))
    assert len(rows)==8*36
    reduced=[]
    for step in range(1,9):
        subset=[r for r in rows if r['step']==step];fields={k:sum(r['field_us'][k] for r in subset)/1000 for k in FIELDS};span=sum(r['span_us'] for r in subset)/1000; reduced.append(dict(step=step,fields_ms=fields,gather_ms=sum(fields.values()),native_ms=sum(r['native_us'] for r in subset)/1000,decision_ms=sum(r['decision_us'] for r in subset)/1000,gap_ms=sum(r['inter_kernel_gap_us'] for r in subset)/1000,span_ms=span))
    gather=sum(v['gather_ms'] for v in reduced);span=sum(v['span_ms'] for v in reduced);heavy=sum(v['fields_ms']['w13_weight']+v['fields_ms']['w2_weight'] for v in reduced);return dict(trace_sha=hashlib.sha256(trace.read_bytes()).hexdigest(),scope='Old mapped eager service, C1, one forward through 40 layers for prefill then eight decode forwards. Denominator is sum of 36 paged expert-chain spans on one hardware stream; excludes four resident layers, attention, inter-layer gaps, host scheduling and inter-stream events. Logical expert traffic and service throughput cannot be reconstructed from durations alone.',prefill_and_decode_gate_count=len(gates),paged_decode_chains=len(rows),steps=reduced,rows=rows,gather_fraction_of_paged_spans=gather/span,matrix_fraction_of_gathers=heavy/gather,metadata_gather_ms=gather-heavy,all_gather_ms=gather,all_paged_spans_ms=span)

if __name__=='__main__':print(json.dumps(report(*map(Path,sys.argv[1:])),indent=2))
