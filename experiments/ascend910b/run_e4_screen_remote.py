"""Three independently launched slot-count variants, same/mixed and cold/hot."""
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
CONTAINER='strata-910b-e0-20261116'
mode=sys.argv[1]
assert mode in ('diagnostic','formal')
start=9 if mode=='diagnostic' else 12
reuse_first=sys.argv[2:]==['--reuse-first']
assert not sys.argv[2:] or reuse_first

def run(*args):subprocess.run(args,check=True)

def wait_ready():
    for _ in range(150):
        try:
            if urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=4).status==200:return
        except Exception:time.sleep(3)
    raise RuntimeError('experiment did not become healthy')

for index,slots in enumerate((64,128,192),start):
    phase='e3-candidate-'+str(index)
    if index==start and reuse_first:
        launch=json.loads((ROOT/'evidence'/(phase+'-launch.json')).read_text())
        cmd=launch['command']
        spec=json.loads(cmd[cmd.index('--additional-config')+1])['routed_expert_offload']
        assert spec['policy']=='prefetch' and spec['slots']==slots and spec['enabled']
    else:
        run('sudo','-n','docker','stop','-t','30',CONTAINER)
        run('sudo','-n','docker','start',CONTAINER)
        run('python3',str(ROOT/'launch_candidate_remote.py'),str(index),'candidate','prefetch',str(slots))
    wait_ready()
    run('python3',str(ROOT/'run_screen_cell_remote.py'),phase,mode)
    print(json.dumps({'mode':mode,'slots':slots,'completed':True}),flush=True)
