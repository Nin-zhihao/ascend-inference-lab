"""Standalone migration validation: no old-host service control."""
import argparse, hashlib, json, subprocess, sys, time, traceback, urllib.request
from pathlib import Path
R=Path('/home/labuser/workspace/strata-910b-migration-20261203')
P=R/'project'
IMAGE='quay.nju.edu.cn/ascend/vllm-ascend@sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b'
D=['sudo','-n','docker']
OUT=R/'runs'/'validation-20261204'
OUT.mkdir(exist_ok=True)
def cmd(*args, **kw):
 return subprocess.run(list(map(str,args)),check=True,**kw)
def save(p,x):
 p.write_text(json.dumps(x,indent=2,default=str))
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def mounts(name):
 return [*D,'create','--pull=never','--name',name,'--label','strata.migration=20261204','--network','host','--shm-size=8g','--ulimit','memlock=-1:-1',*sum((['--device','/dev/'+d] for d in ('davinci0','davinci_manager','devmm_svm','hisi_hdc')),[]),'-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',str(P)+':/experiment:ro','-v',str(R)+':/migration','-v',str(R/'models/w4-canonical')+':/models/35b-w4:ro','-v',str(R/'models/w8-canonical')+':/models/35b:ro','--entrypoint','/bin/bash']
def smoke():
 name='strata-migration-20261204-smoke'
 inspect=json.loads(subprocess.check_output([*D,'image','inspect',IMAGE]))[0]
 assert inspect['Architecture']=='amd64'
 save(OUT/'image.json',inspect)
 cmd(*mounts(name),IMAGE,'-lc','sleep infinity')
 cmd(*D,'start',name)
 code="""import torch,torch_npu,json,os,importlib.metadata as m,subprocess
x=torch.arange(16,device='npu',dtype=torch.float16).reshape(4,4)
y=(x@x.T).cpu(); assert torch.equal(y,torch.arange(16,dtype=torch.float16).reshape(4,4)@torch.arange(16,dtype=torch.float16).reshape(4,4).T)
z={k:m.version(k) for k in ('torch','torch-npu','vllm','vllm-ascend')}
z['device']=torch.npu.get_device_name(0);z['matmul']=y.tolist();z['env']={k:os.getenv(k) for k in ('ASCEND_HOME_PATH','ASCEND_OPP_PATH','SOC_VERSION')}
z['source']={k:subprocess.run(['git','-C','/vllm-workspace/'+k,'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() for k in ('vllm','vllm-ascend')}
print(json.dumps(z,indent=2))"""
 try:
  r=cmd(*D,'exec',name,'python3','-c',code,capture_output=True,text=True)
  (OUT/'smoke.stdout').write_text(r.stdout);(OUT/'smoke.stderr').write_text(r.stderr)
  print(r.stdout,flush=True)
 finally: cmd(*D,'stop','-t','10',name)
def verify():
 manifests={'w4-canonical':{**read(R/'w4-frozen-manifest.json')['shard_sha256'],**read(R/'w4-frozen-manifest.json')['output_metadata_sha256']},'w8-canonical':{k:v['sha256'] for k,v in read(R/'baseline-manifest.json')['frozen_checkpoint_files'].items()}}
 rows=[]
 for model,files in manifests.items():
  for name,expected in files.items():
   f=R/'models'/model/name
   actual=hashlib.file_digest(f.open('rb'),'sha256').hexdigest() if f.is_file() else None
   rows.append(dict(model=model,file=name,expected=expected,actual=actual,passed=expected==actual))
 save(OUT/'models.json',rows)
 assert all(r['passed'] for r in rows),[r for r in rows if not r['passed']]
 print('MODEL_HASH_PASS',len(rows),flush=True)

def http(path, body=None, timeout=10):
 req=urllib.request.Request('http://127.0.0.1:18081/'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r: return r.read()
def rpc(method): return json.loads(http('collective_rpc',dict(method=method),120))['results'][0]
def case(stage):
 dst=OUT/stage; dst.mkdir()
 inputs=R/'frozen-mixed-domain-1024.json'
 assert inputs.is_file(), 'frozen input must be staged before starting a container'
 candidate=stage.startswith('candidate')
 graph=stage=='stock-graph-mtp2'
 source=P/'round2'/('routing-242-src' if candidate else 'w4-stock-237-src')
 template=P/'round2'/('slot-freeze-242/w4-eager-candidate.json' if candidate else 'w4-stock-modes-237/eager-no-mtp/launch.json')
 cfg=read(template); argv=cfg['command']; env=cfg['env']
 if graph:
  sys.path.insert(0,str(source));from graph_launch import launch_plan
  for k in ('--max-num-seqs','--max-num-batched-tokens','--compilation-config'):
   i=argv.index(k);del argv[i:i+2]
  argv.remove('--enforce-eager')
  plan=launch_plan(16,2,4096,'FULL_DECODE_ONLY',cover_draft_decode=True)
  argv+=plan['argv'];cfg['graph']=plan
 env['PYTHONPATH']='/experiment/round2/'+source.name+':/experiment'
 env['ASCEND_RT_VISIBLE_DEVICES']='0'
 name='strata-migration-20261204-'+stage
 create=mounts(name)
 for k,v in env.items():create+=['-e',k+'='+v]
 import shlex
 create += [IMAGE,'-lc','exec '+shlex.join(argv)]
 cfg.update(image=IMAGE,host='x86-lab',architecture='amd64',migration=True)
 save(dst/'launch.json',cfg)
 exists=subprocess.run([*D,'inspect',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
 if not exists:cmd(*create)
 if candidate and not exists:
  tgt='/vllm-workspace/vllm-ascend/vllm_ascend/'
  expected=cfg['overlay_sha256']; actual={}
  for f,h in expected.items():
   actual[f]=hashlib.file_digest((source/f).open('rb'),'sha256').hexdigest()
  assert actual==expected
  cmd(*D,'cp',source/'expert_offload',name+':'+tgt)
  for f,t in [('ascend_config.py','ascend_config.py'),('modelslim_config.py','quantization/configs/modelslim_config.py')]:cmd(*D,'cp',source/f,name+':'+tgt+t)
  save(dst/'overlay.json',actual)
 status={'status':'STARTING','stage':stage}
 save(dst/'status.json',status)
 try:
  cmd(*D,'start',name)
  limit=time.monotonic()+720
  while time.monotonic()<limit:
   state=json.loads(subprocess.check_output([*D,'inspect',name]))[0]['State']
   if not state['Running']:raise RuntimeError('engine exited: '+str(state))
   try:
    http('health',timeout=3);break
   except OSError:time.sleep(3)
  else:raise TimeoutError('engine readiness exceeded 720 seconds')
  save(dst/'allocation.json',rpc('describe_routed_offload' if candidate else 'describe_frozen_kv'))
  (dst/'hbm-ready.txt').write_bytes(subprocess.check_output(['npu-smi','info']))
  # Use the existing frozen input bytes, never synthesize replacement prompts.
  inputs=R/'frozen-mixed-domain-1024.json'
  assert inputs.exists()
  save(dst/'freeze.json',dict(engine_launch=cfg,input_tokens=1024,input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),phase='migration short diagnostic; not formal acceptance'))
  for n in (1,4,8,16):
   if graph:save(dst/f'c{n}-captures.json',rpc('begin_graph_trace'))
   (dst/f'c{n}-metrics-before.txt').write_bytes(http('metrics'))
   args=['python3',str(P/'benchmark.py'),'--inputs',str(inputs),'--freeze',str(dst/'freeze.json'),'--output',str(dst/f'c{n}'),'--output-tokens','32','--concurrency',str(n),'--requests',str(n)]
   with (dst/f'c{n}-benchmark.log').open('w') as f:cmd(*args,stdout=f,stderr=subprocess.STDOUT,timeout=600)
   (dst/f'c{n}-metrics-after.txt').write_bytes(http('metrics'))
   if graph:save(dst/f'c{n}-dispatch.json',rpc('end_graph_trace'))
   if candidate:save(dst/f'c{n}-offload.json',rpc('describe_routed_offload'))
   print(stage,'C'+str(n),'PASS',read(dst/f'c{n}/summary.json')['output_tokens_s'],flush=True)
  status={'status':'PASS_SHORT_DIAGNOSTIC','formal_acceptance':False}
 except Exception:
  status={'status':'FAIL','error':traceback.format_exc()};raise
 finally:
  save(dst/'status.json',status)
  with (dst/'engine.log').open('wb') as f:subprocess.run([*D,'logs',name],stdout=f,stderr=subprocess.STDOUT)
  subprocess.run([*D,'stop','-t','25',name],check=False)
  (dst/'hbm-after.txt').write_bytes(subprocess.check_output(['npu-smi','info']))

if __name__=='__main__':
 try:
  if sys.argv[1]=='smoke':smoke()
  elif sys.argv[1]=='verify':verify()
  else:case(sys.argv[1])
 except Exception:
  (OUT/(sys.argv[1]+'-failure.txt')).write_text(traceback.format_exc());raise
