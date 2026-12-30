import json, pathlib, urllib.request

root = pathlib.Path(__file__).parent
base = 'http://127.0.0.1:18440'
with urllib.request.urlopen(base+'/v1/models', timeout=15) as response:
    models = json.load(response)
(root/'models.json').write_text(json.dumps(models, indent=2))
body = {'model':'Qwen4-35B-A3B','messages':[{'role':'user','content':'What is 17 + 25? Reply with only the number.'}], 'temperature':0, 'max_tokens':32, 'chat_template_kwargs':{'enable_thinking':False}}
request = urllib.request.Request(base+'/v1/chat/completions', json.dumps(body).encode(), {'Content-Type':'application/json'})
with urllib.request.urlopen(request, timeout=180) as response:
    output = json.load(response)
(root/'smoke.json').write_text(json.dumps(output, indent=2, ensure_ascii=False))
assert output['choices'][0]['message']['content'].strip() == '42', output
print('PASS: expected 42, got 42')
