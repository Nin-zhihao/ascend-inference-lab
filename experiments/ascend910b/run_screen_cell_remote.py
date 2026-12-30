"""Cold/hot E4 screening on the currently running exact fixed-KV candidate."""
import json
import pathlib
import subprocess
import sys
import urllib.request

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
phase=sys.argv[1]
assert phase.replace('-','').isalnum()
diagnostic=len(sys.argv)>2 and sys.argv[2]=='diagnostic'
corpus=json.loads((root/'e4-screen-inputs/manifest.json').read_bytes())
launch=json.loads((root/(phase+'-launch.json')).read_bytes())
assert '--profiler-config' not in launch['command'], 'formal screen timing must not enable profiling'
collect=['python3',str(root.parent/'collect_kv_remote.py'),'describe_routed_offload']


def reset_cache():
    req=urllib.request.Request('http://127.0.0.1:18081/collective_rpc',data=b'{"method":"reset_expert_cache_probe"}',
                               headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as r:
        assert json.load(r)['results']==[{'runtimes_cleared':1}]

for domain in ('same-domain','mixed-domain'):
    input_file=root/'e4-screen-inputs'/(domain+'.json')
    for temperature in ('cold','hot'):
        # Both runs begin with identical prompt order. Cold clears expert
        # residence only; hot retains it. Prefix cache remains disabled.
        if temperature=='cold':reset_cache()
        label=phase+'-'+domain+'-'+temperature+('-diagnostic' if diagnostic else '')
        subprocess.run(collect+[label+'-before.json'],check=True)
        freeze=root/(label+'-freeze.json')
        assert not freeze.exists()
        freeze.write_text(json.dumps({'input_tokens':1024,'input_sha256':corpus['files'][domain]['sha256'],
                                     'engine_launch':launch,'phase':'E4 initial short screen, not formal' if diagnostic else 'E4 screening','cache_state':temperature},indent=2))
        args=['sudo','-n','docker','exec','strata-910b-e0-20261116','python3','/experiment/benchmark.py',
              '--inputs','/experiment/evidence/e4-screen-inputs/'+domain+'.json',
              '--freeze','/experiment/evidence/'+freeze.name,'--output','/experiment/evidence/'+label,
              '--concurrency','8','--requests','8' if diagnostic else '40','--output-tokens','32' if diagnostic else '1024']
        subprocess.run(args,check=True)
        subprocess.run(collect+[label+'-stats.json'],check=True)
