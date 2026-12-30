"""Record host CPU occupancy by interval and external top consumers, without command arguments."""
import argparse,json,os,subprocess,time
from pathlib import Path

def current():
    start=time.monotonic();raw=Path('/proc/stat').read_text().splitlines();cpu={}
    for line in raw:
        f=line.split()
        if f and (f[0]=='cpu' or f[0][3:].isdigit() and f[0].startswith('cpu')):
            vals=list(map(int,f[1:9]));cpu[f[0]]=(sum(vals),vals[3]+vals[4])
    proc={}
    for file in Path('/proc').glob('[0-9]*/stat'):
        try:
            s=file.read_text();f=s[s.rindex(')')+2:].split();proc[(int(file.parent.name),int(f[19]))]=int(f[11])+int(f[12])
        except (OSError,ValueError,IndexError):continue
    return time.monotonic(),time.time(),cpu,proc,time.monotonic()-start

def watch(root):
    cid=(root/'container.txt').read_text().strip();assert len(cid)==64
    cfg=json.loads(subprocess.check_output(['docker','inspect',cid]))[0];assert cfg['Id']==cid and cfg['Name']=='/strata-hybrid-'+root.name
    pid=cfg['State']['Pid'];assert pid>0;cg=Path('/proc')/str(pid)/'cgroup';target=cg.read_text();assert cid in target
    hz=os.sysconf('SC_CLK_TCK');last=current()
    with (root/'host-cpu-intervals.jsonl').open('x') as out:
        while cg.exists():
            time.sleep(10)
            if not cg.exists() or cg.read_text()!=target:break
            rec=current();dt=rec[0]-last[0];rank=sorted(((v-last[3][k],k) for k,v in rec[3].items() if k in last[3]),reverse=True);external=[]
            for diff,(p,ticks) in rank:
                if diff<=0:break
                try:
                    path=Path('/proc')/str(p);group=(path/'cgroup').read_text().strip();s=(path/'stat').read_text();f=s[s.rindex(')')+2:].split();assert int(f[19])==ticks
                except (OSError,ValueError,IndexError,AssertionError):continue
                if cid in group:continue
                external.append(dict(pid=p,start_ticks=ticks,comm=s[s.index('(')+1:s.rindex(')')],cgroup=group,cores=diff/hz/dt));
                if len(external)>=3:break
            busy={}
            for k,(total,idle) in rec[2].items():
                if k not in last[2]:continue
                t,i=last[2][k];delta=total-t
                if delta>0:busy[k]=1-(idle-i)/delta
            out.write(json.dumps(dict(start=last[1],end=rec[1],span_s=dt,scan_s=rec[4],busy=busy,top_external=external))+'\n');out.flush();last=rec

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('run',type=Path);watch(a.parse_args().run)
