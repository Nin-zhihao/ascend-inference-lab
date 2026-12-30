"""Install the targeted E3 patch and launch in the already isolated container."""
import datetime
import json
import pathlib
import shlex
import subprocess
import sys

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
container='strata-910b-e0-20261116'
attempt=sys.argv[1]
assert attempt.isdecimal()
mode=sys.argv[2] if len(sys.argv)>2 else 'candidate'
assert mode in ('candidate','b1-disabled','b0-original')
log='e3-'+mode+'-'+attempt
assert not (root/'evidence'/(log+'.log')).exists()
for relative in ['vllm_ascend/ascend_config.py','vllm_ascend/quantization/configs/modelslim_config.py',
                 *['vllm_ascend/expert_offload/'+n for n in ['config.py','storage.py','slots.py','binding.py','prefetch.py']]]:
    if mode=='b0-original':
        if '/expert_offload/' in relative:continue
        source=root/'pristine'/relative.replace('/','__')
    else:
        source=root/'candidate'/relative
    subprocess.run(['sudo','-n','docker','cp',str(source),container+':/vllm-workspace/vllm-ascend/'+relative],check=True)
launch=json.loads((root/'evidence/e1-e1-kv-observed-launch.json').read_text())
cmd=launch['command']; pos=cmd.index('--additional-config')+1
extra=json.loads(cmd[pos]);
if mode!='b0-original':
    policy=sys.argv[3] if len(sys.argv)>3 else 'cache'
    slots=int(sys.argv[4]) if len(sys.argv)>4 else 128
    assert policy in ('reactive','cache','prefetch') and slots in (16,64,128,192)
    extra['routed_expert_offload']={'enabled':mode=='candidate','slots':slots,'host_budget_bytes':40*1024**3,'pinned_staging_bytes':96*1024**2,'policy':policy}
cmd[pos]=json.dumps(extra)
launch.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase=log,source_modified=mode!='b0-original')
if len(sys.argv)>5:
    assert sys.argv[5]=='profile'
    cmd+=['--profiler-config',json.dumps({'profiler':'torch','torch_profiler_dir':'/experiment/evidence/'+log+'-profile',
                                       'ignore_frontend':True,'torch_profiler_with_stack':False})]
(root/'evidence'/(log+'-launch.json')).write_text(json.dumps(launch,indent=2))
args=['sudo','-n','docker','exec','-d']
for k,v in launch['env'].items(): args+=['-e',k+'='+v]
args+=[container,'bash','-lc','exec '+' '.join(shlex.quote(x) for x in cmd)+' > /experiment/evidence/'+log+'.log 2>&1']
subprocess.run(args,check=True)
print(json.dumps({'phase':log,'env':launch['env']}))
