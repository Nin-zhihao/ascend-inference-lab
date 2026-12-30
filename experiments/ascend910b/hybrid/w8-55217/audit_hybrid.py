"""Compute intersection of actual NPU kernel intervals and timestamped CPU cold jobs."""
import argparse,json,collections
from pathlib import Path

def intervals(events):
    out=[]
    for a,b in sorted(events):
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out

def audit(root,c):
    file=root/f'c{c}.json';summary=json.loads(file.read_text());e=json.loads(Path(str(file)+'.trace.json').read_text());cpu=json.loads(Path(str(file)+'.cpu.json').read_text());assert len(cpu)==2
    for label,(start,end) in zip(('serial','parallel'),cpu):
        t,= [z for z in e if z.get('name')=='hybrid_'+label and z['ph']=='X']; a=float(t['ts']);b=a+float(t['dur']);start/=1e3;end/=1e3; assert a<=start<end<=b,(a,start,end,b)
        events=[z for z in e if z['ph']=='X' and 'ts' in z and a<=float(z['ts'])<b and any(v in z.get('name','').lower() for v in ['groupedmatmul','dequantswiglu','moeinitrouting','moefinalizerouting'])]; assert len(events)>=5, [z['name'] for z in events]
        spans=intervals((float(z['ts']),float(z['ts'])+float(z['dur'])) for z in events);duration=sum(y-x for x,y in spans);overlap=sum(max(0,min(end,y)-max(start,x)) for x,y in spans)
        summary['timing'][label].pop('samples_us');summary['timing'][label].update(profile_cpu_us=end-start,profile_native_us=duration,profile_overlap_us=overlap,profile_kernels=[z['name'] for z in events])
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps([audit(a.root,c) for c in [8,16]],indent=2))
