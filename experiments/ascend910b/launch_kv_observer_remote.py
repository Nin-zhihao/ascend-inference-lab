"""原版B0加只读RPC观测扩展；仅监听127.0.0.1:18081，不改引擎源码。"""
import datetime
import json
import pathlib
import shlex
import subprocess

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
name='strata-910b-e0-20261116'
phase='e1-kv-observed'
prior_manifest=root/'evidence'/('e1-'+phase+'-launch.json')
retry=prior_manifest.exists()
if retry:
    log=root/'evidence/e1-kv-observed.log'
    raw=subprocess.check_output(['sudo','-n','cat',str(log)])
    assert b"torch.dtype'> is not serializable" in raw
    saved=root/'evidence/e1-kv-observed-attempt1.log'
    assert not saved.exists()
    saved.write_bytes(raw)
    (root/'evidence/e1-kv-observed-attempt1-launch.json').write_bytes(prior_manifest.read_bytes())
prod=json.loads(subprocess.check_output(['sudo','-n','docker','inspect','qwen38-27b-vllm']))[0]
assert prod['State']['Running'] or retry
env_manifest=json.loads((root/'evidence/environment.json').read_text())
assert prod['Id']==env_manifest['production_container_id']
import hashlib
for filename,expected in env_manifest['production_script_sha256'].items():
    assert hashlib.sha256(pathlib.Path(filename).read_bytes()).hexdigest()==expected
if prod['State']['Running']:
    subprocess.run(['sudo','-n','docker','stop','-t','60','qwen38-27b-vllm'],check=True)
    (root/'evidence/window-e2-stopped.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'production_id':prod['Id']}))
if retry:
    subprocess.run(['sudo','-n','docker','stop','-t','10',name],check=True)
subprocess.run(['sudo','-n','docker','start',name],check=True)
launch=json.loads((root/'evidence/e1-fixed-kv-eager-launch.json').read_text())
command=launch['command']+['--worker-extension-cls','kv_observer.KVObserver']
env=launch['env']; env.update(PYTHONPATH='/experiment',VLLM_SERVER_DEV_MODE='1',VLLM_LOGGING_LEVEL='INFO')
launch.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=phase,command=command,env=env,observer='Read-only KV storage inspection; not a performance run')
(root/'evidence'/('e1-'+phase+'-launch.json')).write_text(json.dumps(launch,indent=2))
args=['sudo','-n','docker','exec','-d']
for k,v in env.items(): args+=['-e',k+'='+v]
args+=[name,'bash','-lc','exec '+' '.join(shlex.quote(x) for x in command)+' > /experiment/evidence/e1-kv-observed.log 2>&1']
subprocess.run(args,check=True)
print(json.dumps(launch,indent=2))
