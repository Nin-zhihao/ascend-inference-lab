"""Finish pending G1, including separately instrumented traces; same window only."""
import json
import pathlib
import subprocess
import time
import urllib.request

ROOT=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
EVIDENCE=ROOT/'evidence'
CONTAINER='strata-910b-e0-20261116'


def run(*args):
    subprocess.run(args,check=True)


def docker(*args):
    run('sudo','-n','docker',*args)


def wait_ready():
    for _ in range(120):
        try:
            if urllib.request.urlopen('http://127.0.0.1:18081/health',timeout=4).status==200:return
        except Exception:time.sleep(3)
    raise RuntimeError('isolated G1 engine did not become healthy')


def restart(phase,mode):
    docker('stop','-t','30',CONTAINER)
    docker('start',CONTAINER)
    run('python3',str(ROOT/'launch_candidate_remote.py'),phase,mode)
    wait_ready()


def traces(mode):
    logfile='g1-'+mode+'-trace.log'
    cmd='exec python3 /experiment/g1_suite.py '+mode+' --prefix trace- --only-layer-traces > /experiment/evidence/'+logfile+' 2>&1'
    docker('exec',CONTAINER,'bash','-lc',cmd)
    print(json.dumps({'trace_phase':mode,'log':str(EVIDENCE/logfile)}),flush=True)


def audit():
    name='g1-formal-audit.json'
    docker('exec',CONTAINER,'python3','/experiment/audit_g1.py','/experiment/evidence','/experiment/evidence/'+name)


deadline=time.monotonic()+7200
logpath=str(EVIDENCE/'g1-candidate-suite.log')
started=False
while time.monotonic()<deadline:
    log=subprocess.check_output(['sudo','-n','cat',logpath]).decode(errors='replace')
    if 'Traceback' in log:
        raise RuntimeError('candidate G1 suite failed; see '+logpath)
    if 'g1-candidate-image-099 done' in log:
        if log.count('g1-candidate-text-')!=200 or log.count('g1-candidate-image-')!=100:
            raise RuntimeError('unexpected G1 completed counts')
        started=True
        break
    time.sleep(8)
if not started:raise TimeoutError('candidate G1 did not complete in the bounded window')
restart('2','b0-original')
traces('b0')
restart('4','candidate')
traces('candidate')
audit()
