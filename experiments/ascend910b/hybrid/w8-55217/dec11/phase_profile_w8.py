"""Break down an archived NPU profiler capture by host step windows and named lanes."""
import collections
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path


def union(rows):
    end=float('-inf'); duration=0
    for a,b in sorted(rows):
        duration+=max(0,b-max(a,end));end=max(b,end)
    return duration


def report(path):
    doc=json.loads(gzip.decompress(path.read_bytes())); events=doc if isinstance(doc,list) else doc['traceEvents']
    lanes={e['pid']:e['args']['name'] for e in events if e.get('name')=='process_name' and e.get('ph')=='M'}
    assert {'Ascend Hardware','CANN','Python'}<=set(lanes.values())
    events=[(float(e['ts']),float(e['ts'])+float(e['dur']),e['name'],lanes.get(e['pid'])) for e in events if e.get('ph')=='X' and float(e.get('dur',0))>0]
    windows=sorted((a,b,n) for a,b,n,l in events if l=='Python' and re.fullmatch(r'step\[(EXTEND bs=1 toks=1024|DECODE bs=1)\]',n));assert len(windows)==9
    assert all(b<=c for (_,b,_),(c,_,_) in zip(windows,windows[1:]));assert 'EXTEND' in windows[0][2] and all('DECODE' in n for _,_,n in windows[1:])
    def classify(l,n):
        if l=='CANN' and n=='AscendCL@aclrtMemcpy':return 'host_acl_memcpy'
        if l=='CANN' and n=='AscendCL@aclrtSynchronizeStreamWithTimeout':return 'host_acl_sync'
        if l=='Python' and n=='aten::copy_':return 'host_aten_copy'
        if l=='Ascend Hardware':
            if n=='_rows':return 'device_mapped_row_gather'
            if n=='fast_decide':return 'device_pager_decision'
            if 'GroupedMatmul' in n:return 'device_grouped_matmul'
            if 'MEMCPY' in n:return 'device_explicit_memcpy'
    out=[]
    for a,b,label in windows:
        groups=collections.defaultdict(list)
        for start,end,n,l in events:
            if end<=a or b<=start:continue
            span=(max(a,start),min(b,end));g=classify(l,n)
            if g:groups[g].append(span)
        out.append(dict(step=label,wall_ms=(b-a)/1000,groups={k:dict(intersecting_events=len(v),union_ms=union(v)/1000) for k,v in groups.items()}))
    summary={}
    for kind,items in [('prefill',out[:1]),('decode',out[1:])]:
        names=sorted(set().union(*(r['groups'] for r in items)));summary[kind]=dict(wall_ms=sum(r['wall_ms'] for r in items),groups={k:dict(intersecting_events=sum(r['groups'].get(k,{}).get('intersecting_events',0) for r in items),union_ms=sum(r['groups'].get(k,{}).get('union_ms',0) for r in items)) for k in names})
    return dict(trace_sha=hashlib.sha256(path.read_bytes()).hexdigest(),summary=summary,steps=out,scope='Profiled mapped eager predecessor, single 1K C1 prompt, 8 decode steps. Host step annotations bound the windows; device intervals may cross host boundaries. Per-category interval unions may overlap other categories; the trace does not label physical bytes/direction for ACL memcpy. Raw response absent from the interrupted historical profile export; no throughput or accuracy qualification from this trace.')


if __name__=='__main__':print(json.dumps(report(Path(sys.argv[1])),indent=2))
