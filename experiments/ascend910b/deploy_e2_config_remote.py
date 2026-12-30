"""Stage only reviewed candidate files in the isolated container, with pristine copies."""
import pathlib
import subprocess

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116')
container='strata-910b-e0-20261116'
native='/vllm-workspace/vllm-ascend'
files=['vllm_ascend/ascend_config.py','vllm_ascend/quantization/configs/modelslim_config.py']
saved=root/'pristine'
saved.mkdir(exist_ok=True)
for name in files:
    out=saved/name.replace('/','__')
    assert not out.exists()
    subprocess.run(['sudo','-n','docker','cp',container+':'+native+'/'+name,str(out)],check=True)
    subprocess.run(['sudo','-n','docker','cp',str(root/'candidate'/name),container+':'+native+'/'+name],check=True)
subprocess.run(['sudo','-n','docker','cp',str(root/'candidate/vllm_ascend/expert_offload'),container+':'+native+'/vllm_ascend/expert_offload'],check=True)
print('isolated config candidate installed; original files retained in pristine/')
