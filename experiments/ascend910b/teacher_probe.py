"""One same-prefix logit diagnostic, preserved per step; use the isolated server only."""
import argparse
import json
import pathlib
import urllib.request

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
parser=argparse.ArgumentParser()
parser.add_argument('name')
parser.add_argument('--force-from')
parser.add_argument('--force-full',action='store_true')
parser.add_argument('--sequence',type=int,default=4)
parser.add_argument('--steps',type=int,default=32)
args=parser.parse_args()


def post(route, data, timeout):
    req=urllib.request.Request('http://127.0.0.1:18081/'+route,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.load(response)


source=None if args.force_from is None else json.loads((root/('e3-logits-'+args.force_from)/'observed.json').read_bytes())['argmax']
print(post('collective_rpc',{'method':'arm_logit_probe','kwargs':{'name':args.name,'forced_ids':source,'steps':args.steps,'force_full':args.force_full}},60),flush=True)
ids=json.loads((root/'e1-paired-inputs.json').read_bytes())[args.sequence]
data={'model':'strata-baseline-35b','prompt':ids,'temperature':0,'max_tokens':args.steps,'ignore_eos':True,'stream':False}
response=post('v1/completions',data,600)
assert response['usage']['completion_tokens']==args.steps
print(json.dumps(response),flush=True)
