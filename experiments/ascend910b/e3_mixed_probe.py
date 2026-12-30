"""Record an actual mixed MRV2 batch and verify its full-layer fallback."""
import concurrent.futures
import ast
import json
import pathlib
import time
import urllib.request

ROOT=pathlib.Path('/experiment/evidence')
OUTPUT=ROOT/'e3-mixed-probe.json'
assert not OUTPUT.exists()


def req(path, body):
    source=urllib.request.Request('http://127.0.0.1:18081/'+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(source,timeout=180) as response:
        return json.load(response)


def generate(ids,tokens):
    result=req('v1/completions',{'model':'strata-baseline-35b','prompt':ids,'temperature':0,'max_tokens':tokens,'ignore_eos':True})
    assert result['usage']['prompt_tokens']==len(ids) and result['usage']['completion_tokens']==tokens
    return result


tokens=json.loads((ROOT/'e1-paired-inputs.json').read_bytes())
armed=req('collective_rpc',{'method':'arm_mixed_batch_probe'})
print(json.dumps({'armed':armed}),flush=True)
assert armed['results'] in ([True],True,['True'])
with concurrent.futures.ThreadPoolExecutor(4) as executor:
    # Start short inputs that decode long enough for staggered arrivals.
    a=executor.submit(generate,tokens[0][:128],64)
    time.sleep(4)
    rest=[executor.submit(generate,tokens[i],8) for i in range(1,4)]
    outputs=[a.result(),*(job.result() for job in rest)]
rows=req('collective_rpc',{'method':'read_mixed_batch_probe'})['results'][0]
if isinstance(rows,str):rows=ast.literal_eval(rows)
mixed=[row for row in rows if row['prefill']>0 and row['decode']>0]
result={'passed':bool(mixed) and all(row['fallback_used'] for row in mixed),
        'mixed_batches':len(mixed),'rows':rows,'responses':outputs}
OUTPUT.write_text(json.dumps(result,indent=2))
print(json.dumps({'passed':result['passed'],'mixed_batches':len(mixed),'records':len(rows)}))
assert result['passed']
