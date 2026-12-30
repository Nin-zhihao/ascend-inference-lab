"""E0：保存目标机标识、镜像内版本/源码和 checkpoint 哈希，不访问 NPU。"""
import datetime
import hashlib
import json
import pathlib
import platform
import subprocess
import urllib.request

ROOT = pathlib.Path('/home/armuser/strata-910b-poc-20261116')
IMAGE = 'quay.io/ascend/vllm-ascend:v0.30.0'
MODEL = pathlib.Path('/home/armuser/.cache/modelscope/models/Eco-Tech--Qwen3.6-35B-A3B-w8a8/snapshots/master')
ROOT.mkdir(exist_ok=True)
(ROOT/'evidence').mkdir(exist_ok=True)


def run(args):
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(str(args[:5]) + ': ' + p.stdout.decode(errors='replace')[-3000:])
    return p.stdout.decode()


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


prod = json.loads(run(['sudo','-n','docker','inspect','qwen38-27b-vllm']))[0]
image = json.loads(run(['sudo','-n','docker','image','inspect',IMAGE]))[0]
(ROOT/'evidence/production-inspect.json').write_text(json.dumps(prod,indent=2))
unit = run(['sudo','-n','systemctl','cat','qwen38-vllm'])
(ROOT/'evidence/production-unit.txt').write_text(unit)
scripts={}
for name in ['deploy_qwen38_docker_portfix.sh','run_qwen38_warmed.sh','warmup_qwen38_prefill.py']:
    p=pathlib.Path('/home/armuser/workspace')/name
    scripts[str(p)] = sha(p)
    (ROOT/'evidence'/name).write_bytes(p.read_bytes())
    if name.endswith('.sh'):
        run(['bash','-n',str(ROOT/'evidence'/name)])
cpu_code = '''import json,os,subprocess,importlib.metadata as m,pathlib
d={'versions':{n:m.version(n) for n in ['vllm','vllm-ascend','torch','torch-npu']},'env':{k:os.environ.get(k) for k in ['SOC_VERSION','ASCEND_HOME_PATH','ASCEND_OPP_PATH']},'source':{}}
for repo in ['vllm','vllm-ascend']:
 p='/vllm-workspace/'+repo
 q=subprocess.run(['git','-C',p,'rev-parse','HEAD'],capture_output=True,text=True)
 d['source'][repo]={'sha':q.stdout.strip(),'exit':q.returncode}
 print('SOURCE_RULES',repo)
 for n in ['AGENTS.md','CONTRIBUTING.md']:
  f=pathlib.Path(p)/n
  if f.exists(): print(n+'\\n'+f.read_text())
print('IMAGE_MANIFEST_JSON='+json.dumps(d))
'''
cpu_output=run(['sudo','-n','docker','run','--rm','--network','none','--entrypoint','python3',IMAGE,'-c',cpu_code])
(ROOT/'evidence/image-cpu-inspection.txt').write_text(cpu_output)
manifest={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'hostname':platform.node(),'architecture':platform.machine(),'kernel':platform.release(),'driver':pathlib.Path('/usr/local/Ascend/driver/version.info').read_text(),'npu_platform':pathlib.Path('/usr/local/Ascend/cann-9.0.0/aarch64-linux/data/platform_config/Ascend910B4-1.ini').read_text(),'image':{'id':image['Id'],'digests':image['RepoDigests'],'architecture':image['Architecture']},'image_runtime':json.loads(cpu_output.split('IMAGE_MANIFEST_JSON=')[-1]),'production_container_id':prod['Id'],'production_script_sha256':scripts,'checkpoint':{}}
for path in sorted(MODEL.iterdir()):
    if path.is_file() and (path.suffix in ('.json','.safetensors') or path.name.endswith('.jinja')):
        print('HASH',path.name,path.stat().st_size,flush=True)
        manifest['checkpoint'][path.name]={'bytes':path.stat().st_size,'sha256':sha(path)}
index=json.loads((MODEL/'quant_model_weights.safetensors.index.json').read_text())
assert set(index['weight_map'].values()) <= set(manifest['checkpoint'])
for endpoint in ['health','version','v1/models']:
    with urllib.request.urlopen('http://127.0.0.1:18080/'+endpoint,timeout=5) as response:
        (ROOT/'evidence'/('production-'+endpoint.replace('/','-')+'.json')).write_bytes(response.read())
(ROOT/'evidence/environment.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print(json.dumps({'root':str(ROOT),'manifest':str(ROOT/'evidence/environment.json'),'image_runtime':manifest['image_runtime'],'weight_shards':len(list(MODEL.glob('*.safetensors')))},ensure_ascii=False))
