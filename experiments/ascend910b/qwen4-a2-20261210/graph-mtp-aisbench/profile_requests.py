import json
from pathlib import Path
import urllib.request


def post(path, payload=None):
    body = b'' if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request('http://127.0.0.1:18440' + path, body, {'Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=1800) as response:
        return response.read()


def generate(size, payload):
    result = json.loads(post('/v1/completions', payload))
    assert result['usage']['prompt_tokens'] == size and result['usage']['completion_tokens'] == 128
    return result


for size in (1024, 131072, 65536, 32768, 16384, 8192):
    prompt = json.loads(Path(f'datasets/{size}.jsonl').read_text().splitlines()[0])['question']
    payload = dict(model='Qwen4-35B-A3B', prompt=prompt, max_tokens=128, temperature=0, ignore_eos=True, add_special_tokens=False)
    try:
        generate(size, payload)
    except Exception as error:
        print(f'{size} preflight: {error}', flush=True)
        if size == 1024:
            raise
        continue
    before = {path.name for path in Path('profile').glob('*_ascend_pt')}
    post('/start_profile', {'profile_prefix': f'input-{size}', 'max_iterations': 80 if size > 65536 else 48})
    try:
        result = generate(size, payload)
        Path(f'profile-request-{size}.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        post('/stop_profile')
    after = {path.name for path in Path('profile').glob('*_ascend_pt')}
    Path(f'profile-request-{size}-traces.txt').write_text('\n'.join(sorted(after - before)) + '\n')
    if size != 1024:
        break
