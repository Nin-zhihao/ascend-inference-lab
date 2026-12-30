"""Capture the original prefill of the frozen 1K diagnostic prompt in resident B0."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

LAYERS = (0, 10, 20, 30, 39)


def route(config):
    import torch
    root = Path(config['root'])
    def save(module, args, output):
        if not (root/'active-prefill').is_file() or not hasattr(module, 'w13_scheme'):
            return
        x, top = args[:2]
        if len(x) != 1024 or module.layer_id not in LAYERS:
            return
        path = root/f'prefill-l{module.layer_id:02}.pt'
        with path.open('xb') as f:
            torch.save(dict(x=x.detach().cpu(), ids=top.topk_ids.detach().cpu(),
                            weights=top.topk_weights.detach().cpu(), output=output.detach().cpu()), f)
    return save


def main():
    source, dest, baseline = map(Path, sys.argv[1:])
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'edaf300c864baab0ccfc198c2d6ce49a6825734df35d34fa16e202172b4bc410'
    ids = json.loads(raw)[0]
    assert len(ids) == 1024
    payload = dict(input_ids=ids, sampling_params=dict(temperature=0, max_new_tokens=1))
    request = urllib.request.Request('http://127.0.0.1:18082/generate', json.dumps(payload).encode(), {'Content-Type':'application/json'})
    marker = dest/'active-prefill'
    marker.touch(exist_ok=False)
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.load(response)
    finally:
        marker.unlink()
    assert answer['output_ids'] == json.loads(baseline.read_text())['output_ids'][:1]
    files = {f'prefill-l{i:02}.pt':hashlib.sha256((dest/f'prefill-l{i:02}.pt').read_bytes()).hexdigest() for i in LAYERS}
    (dest/'fixture-sha.json').write_text(json.dumps(dict(files=files, input_sha256=hashlib.sha256(raw).hexdigest(),output_ids=answer['output_ids']),indent=2))


if __name__ == '__main__':
    main()
