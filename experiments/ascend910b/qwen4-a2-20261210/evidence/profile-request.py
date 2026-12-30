import json, urllib.request

base = 'http://127.0.0.1:18440'
def post(path, body=None):
    data = b'' if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, {'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()

body = {'model':'Qwen4-35B-A3B','prompt':'Explain how to roll up a garden hose.','temperature':0,'max_tokens':16,'ignore_eos':True}
for _ in range(2):
    warmup = json.loads(post('/v1/completions', body))
    assert warmup['usage']['completion_tokens'] == 16
post('/start_profile')
try:
    result = json.loads(post('/v1/completions', body))
    assert result['usage']['completion_tokens'] == 16
    print(json.dumps(result, indent=2))
finally:
    post('/stop_profile')
