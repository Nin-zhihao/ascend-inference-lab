"""Host PSS/RSS/locked pages only for the PIDs in one exact container; independent of HBM."""
import argparse,json,re,time
from pathlib import Path

def sample(cgroup, expected):
    pids=[int(p) for p in (cgroup/'cgroup.procs').read_text().split()];totals={};seen=[]
    for pid in pids:
        proc=Path('/proc')/str(pid)
        try:
            if expected not in (proc/'cgroup').read_text():continue
            raw=(proc/'smaps_rollup').read_text();status=(proc/'status').read_text();keys=('Rss','Pss','Pss_Anon','Pss_File','Locked');vals={}
            for k in keys:
                match=re.search(r'^'+k+r':\s+(\d+) kB',raw,re.M);assert match,k;vals[k]=int(match[1])*1024
            m=re.search(r'^VmLck:\s+(\d+) kB',status,re.M);assert m;vals['VmLck']=int(m[1])*1024
            if expected not in (proc/'cgroup').read_text():continue
        except (FileNotFoundError,ProcessLookupError):continue
        seen.append(pid)
        for k,v in vals.items():totals[k]=totals.get(k,0)+v
    return dict(time=time.time(),pids=seen,**totals) if seen else None

def main():
    import subprocess
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();cid=(a.run/'container.txt').read_text().strip();info=json.loads(subprocess.check_output(['docker','inspect',cid]))[0];assert info['Id']==cid and info['Name']=='/strata-hybrid-'+a.run.name;pid=info['State']['Pid'];rel=next(l[3:] for l in Path(f'/proc/{pid}/cgroup').read_text().splitlines() if l.startswith('0::'));assert cid in rel;cg=Path('/sys/fs/cgroup')/rel.lstrip('/')
    with (a.run/'process-memory.jsonl').open('x') as out:
        while cg.is_dir():
            try:r=sample(cg,rel)
            except FileNotFoundError:break
            if r:out.write(json.dumps(r)+'\n');out.flush()
            time.sleep(2)
if __name__=='__main__':main()
