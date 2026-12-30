"""Control the built-in NPU profiler around frozen prefill/decode requests."""
from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import sys
import urllib.request

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
phase=sys.argv[1]
assert phase.replace('-','').isalnum()
mode=sys.argv[2] if len(sys.argv)>2 else 'c1'
assert mode in ('c1','c8')
out=root/(phase+'-profile-request'+('-c8' if mode=='c8' else '')+'.json')
assert not out.exists()


def call(route,data=None):
    req=urllib.request.Request('http://127.0.0.1:18081/'+route,data=b'' if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=600) as response:
        return response.read()


def completions(prompts):
    def request(prompt):
        payload={'model':'strata-baseline-35b','prompt':prompt,
                 'temperature':0,'max_tokens':32,'ignore_eos':True}
        result=json.loads(call('v1/completions',payload))
        assert result['usage']['prompt_tokens']==1024 and result['usage']['completion_tokens']==32
        return result
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(request,prompts))


inputs=root/('e4-screen-inputs/mixed-domain.json' if mode=='c8' else 'e1-paired-inputs.json')
prompts=json.loads(inputs.read_bytes())
width=8 if mode=='c8' else 1
warm=completions(prompts[:width])
start=width if width==8 else 0
before=json.loads(call('collective_rpc',{'method':'describe_routed_offload','timeout':60}))
call('start_profile')
try:result=completions(prompts[start:start+width])
finally:call('stop_profile')
after=json.loads(call('collective_rpc',{'method':'describe_routed_offload','timeout':60}))
out.write_text(json.dumps({'warm':warm,'measured':result,'phase':phase,'client_concurrency':width,
                           'before':before,'after':after,
                           'not_a_performance_result':True},indent=2))
print('profiler request completed '+phase)
