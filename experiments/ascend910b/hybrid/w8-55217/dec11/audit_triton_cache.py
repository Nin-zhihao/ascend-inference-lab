"""Align device-binary creation timestamps with this run's actual forward log window."""
import datetime
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path


def inventory(run):
    info=json.loads((run/'container.json').read_bytes())[0];cid=info['Id'];cell=run/'cells/1024-128-c8'
    window=[s for s in (cell/'server-window.log').read_text().splitlines() if re.search(r'\] (Prefill|Decode) batch,',s)]
    messages=subprocess.check_output(['sudo','-n','docker','logs','--timestamps',cid],stderr=subprocess.STDOUT).decode().splitlines(); rec=[s.split(' ',1) for s in messages if re.search(r'\] (Prefill|Decode) batch,',s)]; indices=[i for i,v in enumerate(rec) if v[1]==window[0] and [y[1] for y in rec[i:i+len(window)]]==window]; assert len(indices)==1
    times=[datetime.datetime.fromisoformat(s[0].replace('Z','+00:00')).timestamp() for s in rec[indices[0]:indices[0]+len(window)]]; a,b=times[0],times[-1]
    cache='/root/.cache/sglang/triton'; mounts=[m for m in info['Mounts'] if m['Destination']==cache]
    # Only container-private output can attribute a cache write to this process.
    if mounts:return dict(container=cid,shared_mount=mounts[0]['Source'],window_epoch=[a,b],binary_creations=None)
    result=[]
    with subprocess.Popen(['sudo','-n','docker','cp',cid+':'+cache+'/.','-'],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|*') as tar:
            for m in tar:
                if m.isfile() and m.name.endswith('.npubin'):
                    data=tar.extractfile(m).read();result.append(dict(file=m.name,sha256=hashlib.sha256(data).hexdigest(),mtime=m.mtime,in_window=(a<=m.mtime and m.mtime+1<=b)))
        proc.stdout.read(); assert proc.wait()==0
    return dict(container=cid,window_epoch=[a,b],shared_mount=None,binary_creations=result,scope='Docker tar mtime is rounded to seconds; only whole timestamp bins inside the first/last batch-report interval are counted. Creation does not measure compile duration.')

if __name__=='__main__':print(json.dumps(inventory(Path(sys.argv[1])),indent=2))
