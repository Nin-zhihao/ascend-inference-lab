"""只控制本实验容器和已冻结的原容器，保留原配置及容器。"""
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

ROOT=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
CONTAINER='qwen38-27b-vllm'
EXPERIMENT='strata-910b-e0-20261116'
MODEL='/home/armuser/.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master'


def docker(*args):
    return subprocess.check_output(['sudo','-n','docker',*args],stderr=subprocess.STDOUT).decode()


def verify_original():
    m=json.loads((ROOT/'evidence/environment.json').read_text())
    x=json.loads(docker('inspect',CONTAINER))[0]
    assert x['Id']==m['production_container_id'], 'original container changed'
    for p,h in m['production_script_sha256'].items():
        assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h, p
    return x


action=sys.argv[1] if len(sys.argv)>1 else 'preview'
original=verify_original()
if action=='preview':
    assert pathlib.Path(MODEL).is_dir()
    assert pathlib.Path('/dev/davinci3').exists()
    print(json.dumps({'action':'preview','production_id':original['Id'],'running':original['State']['Running'],'experiment':EXPERIMENT,'model':MODEL,'stop':['sudo','-n','docker','stop','-t','60',CONTAINER],'restore':['sudo','-n','docker','start',CONTAINER],'script_hashes_verified':True}))
elif action=='stop':
    assert original['State']['Running'], 'already stopped: inspect evidence before proceeding'
    docker('stop','-t','60',CONTAINER)
    assert not verify_original()['State']['Running']
    (ROOT/'evidence/window-stopped.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_id':original['Id']}))
    print(subprocess.check_output(['npu-smi','info']).decode())
elif action=='create':
    assert not original['State']['Running'], 'production must be stopped first'
    args=['run','-d','--name',EXPERIMENT,'--restart=no','--network','host','--shm-size=8g','--ulimit','memlock=-1:-1']
    for device in ['/dev/davinci3','/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']:
        args+=['--device',device]
    for source,dest in [('/usr/local/Ascend/driver/lib64','/usr/local/Ascend/driver/lib64'),('/usr/local/Ascend/driver/version.info','/usr/local/Ascend/driver/version.info'),('/usr/local/dcmi','/usr/local/dcmi'),('/etc/ascend_install.info','/etc/ascend_install.info')]:
        args+=['-v',source+':'+dest+':ro']
    args+=['-v',str(ROOT)+':/experiment','-v',MODEL+':/models/35b:ro','-e','PYTHONDONTWRITEBYTECODE=1','-e','TRITON_CACHE_DIR=/experiment/cache/triton','--entrypoint','/bin/bash','quay.io/ascend/vllm-ascend:v0.30.0','-lc','exec sleep infinity']
    print(docker(*args))
elif action=='restore':
    p=subprocess.run(['sudo','-n','docker','inspect',EXPERIMENT],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if p.returncode==0:
        docker('stop','-t','30',EXPERIMENT)
    if not original['State']['Running']:
        docker('start',CONTAINER)
    for _ in range(240):
        try:
            urllib.request.urlopen('http://127.0.0.1:18080/health',timeout=3).read()
            models=json.load(urllib.request.urlopen('http://127.0.0.1:18080/v1/models',timeout=3))
            assert models['data'][0]['id']=='qwen3.8-27b-w8a8'
            verify_original()
            print(json.dumps({'restored':True,'model':models['data'][0]['id']}))
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError('production health did not recover within 8 minutes')
else:
    raise ValueError(action)
