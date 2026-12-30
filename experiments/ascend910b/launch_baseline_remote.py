"""E1：在隔离实验容器启动原版35B eager冒烟，不修改任何引擎源码。"""
import datetime
import json
import pathlib
import shlex
import subprocess

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
assert json.loads((root/'evidence/environment.json').read_text())['architecture']=='aarch64'
assert not json.loads(subprocess.check_output(['sudo','-n','docker','inspect','qwen38-27b-vllm']))[0]['State']['Running']
command=['vllm','serve','/models/35b','--host','127.0.0.1','--port','18081','--served-model-name','strata-baseline-35b','--tensor-parallel-size','1','--data-parallel-size','1','--quantization','ascend','--dtype','bfloat16','--max-model-len','4096','--max-num-seqs','1','--max-num-batched-tokens','512','--gpu-memory-utilization','0.85','--enforce-eager','--no-enable-prefix-caching','--limit-mm-per-prompt',json.dumps({'image':1,'video':0}),'--additional-config',json.dumps({'enable_cpu_binding':False,'multistream_overlap_shared_expert':False})]
env={'VLLM_USE_V2_MODEL_RUNNER':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTORCH_NPU_ALLOC_CONF':'expandable_segments:True'}
manifest={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':'E1 smoke only','command':command,'env':env,'MTP':'not configured','prefix_caching':False,'source_modified':False,'dtype_rationale':'Native W8A8 GMM2 uses params_dtype scales. FLOAT16 scale plus FLOAT16 output is rejected for A8W8 per-token (161002); BF16 follows checkpoint config and native operator contract.'}
previous=root/'evidence/e1-baseline.log'
if previous.exists():
    assert b'scale[0] dtype FLOAT16 and y dtype FLOAT16' in subprocess.check_output(['sudo','-n','cat',str(previous)])
    for filename in ['e1-baseline.log','e1-launch.json']:
        src=root/'evidence'/filename
        dst=root/'evidence'/('e1-float16-failed-'+filename)
        assert not dst.exists(), str(dst)
        dst.write_bytes(subprocess.check_output(['sudo','-n','cat',str(src)]))
(root/'evidence/e1-launch.json').write_text(json.dumps(manifest,indent=2))
args=['sudo','-n','docker','exec','-d']
for k,v in env.items(): args+=['-e',k+'='+v]
args+=['strata-910b-e0-20261116','bash','-lc','exec '+' '.join(shlex.quote(x) for x in command)+' > /experiment/evidence/e1-baseline.log 2>&1']
subprocess.run(args,check=True)
print(json.dumps(manifest,indent=2))
