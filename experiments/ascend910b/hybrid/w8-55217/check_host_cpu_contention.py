"""Read-only interval accounting for a host process outside the measured service."""
import argparse,json,os,time
from pathlib import Path

def stat(pid):
    p=Path('/proc')/str(pid);s=(p/'stat').read_text();f=s[s.rindex(')')+2:].split();return dict(jiffies=int(f[11])+int(f[12]),start=int(f[19]),tasks=int(f[17]),cg=(p/'cgroup').read_text().strip())

def sample():
    f=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]));return dict(clock=time.monotonic(),epoch=time.time(),total=sum(f),idle=f[3]+f[4],cpu_psi=Path('/proc/pressure/cpu').read_text().splitlines()[0])

def main(pid,run,out):
    assert run.is_dir();cid=(run/'container.txt').read_text().strip();h=os.sysconf('SC_CLK_TCK');n=os.cpu_count();a=stat(pid);s=sample();result=[]
    for _ in range(6):
        time.sleep(2);b=stat(pid);t=sample();assert a['start']==b['start'] and a['cg']==b['cg'] and cid not in b['cg'];duration=t['clock']-s['clock'];j=b['jiffies']-a['jiffies'];total=t['total']-s['total'];result.append(dict(start=s['epoch'],end=t['epoch'],duration=duration,external_cpu_seconds=j/h,used_logical_cores=j/h/duration,host_busy_fraction=1-(t['idle']-s['idle'])/total,psi=t['cpu_psi']));a,s=b,t
    obj=dict(pid=pid,start_ticks=a['start'],cgroup=a['cg'],host_logical_cpus=n,threads=a['tasks'],run=run.name,container=cid,series=result,mean_used_logical_cores=sum(r['external_cpu_seconds'] for r in result)/sum(r['duration'] for r in result));out.write_text(json.dumps(obj,indent=2));print(json.dumps({k:v for k,v in obj.items() if k!='series'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pid',type=int);p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.pid,a.run,a.out)
