"""Run the B4/B2/B3 diagnostic profiles in the existing isolated window."""
import json
import pathlib
import subprocess
import time
import urllib.request

ROOT=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
BASE=ROOT/'evidence'
CONTAINER='strata-910b-e0-20261116'

def run(*args):subprocess.run(args,check=True)

def wait_ready():
    for _ in range(150):
        try:
            if urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=4).status==200:return
        except Exception:time.sleep(3)
    raise RuntimeError('experiment did not become healthy')

def docker(*args):run('sudo','-n','docker',*args)

for index,policy in [(6,'prefetch'),(7,'reactive'),(8,'cache')]:
    phase='e3-candidate-'+str(index)
    if index!=6:
        docker('stop','-t','30',CONTAINER)
        docker('start',CONTAINER)
        run('python3',str(ROOT/'launch_candidate_remote.py'),str(index),'candidate',policy,'128','profile')
    wait_ready()
    run('python3',str(ROOT/'profile_probe.py'),phase)
    run('python3',str(ROOT/'collect_kv_remote.py'),'describe_routed_offload',f'e4-{policy}-profile-32-stats.json')
    docker('exec',CONTAINER,'python3','/experiment/profile_summarize.py',f'/experiment/evidence/{phase}-profile',f'/experiment/evidence/e4-{policy}-profile-32-summary.json')
    print(json.dumps({'phase':phase,'policy':policy,'profiles_completed':index-5}),flush=True)
