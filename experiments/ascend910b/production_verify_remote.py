"""冻结及对照原服务挂载、镜像、模型和恢复后的实际请求；不读取容器环境变量。"""
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import urllib.request

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
mode=sys.argv[1]
window=sys.argv[2] if len(sys.argv)>2 else ''
assert mode in ('before-restart','restored')
assert not window or window.replace('-','').isalnum()
suffix=('-'+window) if window else ''
out=root/('production-'+mode+'-verify'+suffix+'.json')
assert not out.exists()


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def run(*argv):
    return subprocess.check_output(argv)


original=json.loads((root/'environment.json').read_text())
container=json.loads(run('sudo','-n','docker','inspect',original['production_container_id']))[0]
assert container['Name']=='/qwen38-27b-vllm'
model_mount=next(m for m in container['Mounts'] if m['Destination']=='/models/qwen38-27b-w8a8')
assert not model_mount['RW']
model=pathlib.Path(model_mount['Source'])
weights={p.name:sha(p) for p in sorted(model.iterdir()) if p.is_file() and p.suffix in ('.json','.safetensors')}
assert len([name for name in weights if name.endswith('.safetensors')])==10
scripts={p:sha(pathlib.Path(p)) for p in original['production_script_sha256']}
assert scripts==original['production_script_sha256']
status={'id':container['Id'],'image_id':container['Image'],'entrypoint':container['Config']['Entrypoint'],'cmd':container['Config']['Cmd'],'model_mount':model_mount,'unit_sha256':hashlib.sha256(run('sudo','-n','systemctl','cat','qwen38-vllm')).hexdigest(),'script_sha256':scripts,'model_sha256':weights}
record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':status}
if mode=='restored':
    assert container['State']['Running']
    baseline=root/('production-before-restart-verify'+suffix+'.json')
    if not baseline.exists():baseline=root/'production-before-restart-verify.json'
    assert status==json.loads(baseline.read_text())['status']
    base='http://127.0.0.1:18080'
    with urllib.request.urlopen(base+'/health',timeout=5) as response:
        record['health']=response.status
    with urllib.request.urlopen(base+'/v1/models',timeout=5) as response:
        record['model_ids']=[m['id'] for m in json.load(response)['data']]
    model_id='qwen3.8-27b-w8a8'
    assert model_id in record['model_ids']
    payload={'model':model_id,'prompt':'Complete this arithmetic expression: 2 + 2 =','max_tokens':8,'ignore_eos':True,'temperature':0,'seed':42,'stream':False}
    req=urllib.request.Request(base+'/v1/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as response:
        record['request_http']=response.status
        result=json.load(response)
    assert result['choices'][0]['text'].strip() and result['usage']['completion_tokens']==8
    record.update(request=payload,response=result,passed=True)
out.write_text(json.dumps(record,indent=2,ensure_ascii=False))
print(json.dumps({'mode':mode,'shards':10,'verification':str(out),'health':record.get('health'),'request_http':record.get('request_http')}))
