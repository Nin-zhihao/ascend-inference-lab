#!/usr/bin/env python3
"""New-host-only gates for the Strata migration.
No production stop/start logic is used here. Every command is scoped to the migration root.
"""
import argparse, json, os, subprocess, time

ROOT='/home/labuser/workspace/strata-910b-migration-20261203'
IMAGE='quay.io/ascend/vllm-ascend@sha256:20c355f50b3bacbde215b4068fa7a37c9448b5f092150e2357391a00c815064b'

def sh(c, check=True):
    return subprocess.run(c, shell=True, text=True, capture_output=True, check=check)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage', choices=['env','native','image','models'])
    a=ap.parse_args(); out={"stage":a.stage,"time":time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if a.stage=='env':
        out['host']=sh('hostname').stdout.strip(); out['uname']=sh('uname -a').stdout.strip(); out['npu']=sh('npu-smi info -l').stdout; out['mem']=sh('free -h').stdout; out['disk']=sh('df -h /').stdout
    elif a.stage=='image':
        out['image']=sh(f"sudo -n docker image inspect {IMAGE} --format '{{{{json .RepoDigests}}}} {{{{json .Config.Labels}}}}'",False).stdout
        out['containers']=sh('sudo -n docker ps -a --format "{{.ID}} {{.Names}} {{.Status}}"',False).stdout
    elif a.stage=='models':
        out['w4']=sh(f"sha256sum {ROOT}/models/w4-canonical/*.safetensors {ROOT}/models/w4-canonical/chat_template.jinja {ROOT}/models/w4-canonical/tokenizer_config.json",False).stdout
        out['w8']=sh(f"sha256sum {ROOT}/models/w8-canonical/*.safetensors",False).stdout
    else:
        probe='''import torch, torch_npu
x=torch.arange(16,device="npu",dtype=torch.float16).reshape(4,4)
y=x@x.T
print(torch.__version__)
print(torch_npu.__version__)
print(torch.npu.get_device_name(0))
print(y.cpu())
'''
        p=subprocess.run(['python3','-c',probe],text=True,capture_output=True)
        out['returncode']=p.returncode; out['stdout']=p.stdout; out['stderr']=p.stderr
    os.makedirs(ROOT+'/logs',exist_ok=True); fn=ROOT+f'/logs/gate-{a.stage}.json'; open('/tmp/gate.json','w').write(json.dumps(out,ensure_ascii=False,indent=2)); sh(f"sudo -n cp /tmp/gate.json {fn}"); print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
