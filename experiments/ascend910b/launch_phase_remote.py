"""按命名阶段启动原版正式参数参考；保留所有已有日志并精确控制实验容器。"""
import datetime
import json
import pathlib
import shlex
import subprocess
import sys

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
phase=sys.argv[1]
assert phase in ('formal-eager','formal-graph','fixed-kv-eager')
name='strata-910b-e0-20261116'
manifest_path=root/'evidence'/('e1-'+phase+'-launch.json')
assert not manifest_path.exists(), 'existing phase evidence must be preserved'
prod=json.loads(subprocess.check_output(['sudo','-n','docker','inspect','qwen38-27b-vllm']))[0]
assert not prod['State']['Running']
subprocess.run(['sudo','-n','docker','stop','-t','30',name],check=True)
subprocess.run(['sudo','-n','docker','start',name],check=True)
command=['vllm','serve','/models/35b','--host','127.0.0.1','--port','18081','--served-model-name','strata-baseline-35b','--tensor-parallel-size','1','--data-parallel-size','1','--quantization','ascend','--dtype','bfloat16','--max-model-len','65536','--max-num-seqs','16','--max-num-batched-tokens','4096','--gpu-memory-utilization','0.90','--no-enable-prefix-caching','--limit-mm-per-prompt',json.dumps({'image':1,'video':0}),'--additional-config',json.dumps({'enable_cpu_binding':False,'multistream_overlap_shared_expert':False})]
if phase!='formal-graph':
    command+=['--enforce-eager']
else:
    command+=['--cudagraph-metrics','--compilation-config',json.dumps({'cudagraph_mode':'FULL_AND_PIECEWISE','cudagraph_capture_sizes':list(range(1,17))})]
env={'VLLM_USE_V2_MODEL_RUNNER':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTORCH_NPU_ALLOC_CONF':'expandable_segments:True'}
if phase=='fixed-kv-eager':
    command+=['--kv-cache-memory-bytes','8589934592']
    env['VLLM_LOGGING_LEVEL']='DEBUG'
manifest={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':phase,'command':command,'env':env,'source_modified':False,'MTP':False,'EP':False,'EPLB':False,'prefix_caching':False,'memory_mode':'M2 auto KV; this launch is not a fixed-KV M1 result'}
if phase=='fixed-kv-eager':
    manifest['memory_mode']='M1 explicit 8 GiB KV planning budget, actual allocation/group layout requires verification'
manifest_path.write_text(json.dumps(manifest,indent=2))
args=['sudo','-n','docker','exec','-d']
for k,v in env.items(): args+=['-e',k+'='+v]
args+=[name,'bash','-lc','exec '+' '.join(shlex.quote(x) for x in command)+' > /experiment/evidence/e1-'+phase+'.log 2>&1']
subprocess.run(args,check=True)
print(json.dumps(manifest,indent=2))
