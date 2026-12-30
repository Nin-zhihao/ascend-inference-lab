"""Compare greedy slot-local outputs with C1; count actual forward batch rows."""
import json
import sys
import urllib.request
from pathlib import Path


def generate(text):
    data = {'text': text, 'sampling_params': {'temperature': 0, 'max_new_tokens': 12}}
    req = urllib.request.Request('http://127.0.0.1:18082/generate', json.dumps(data).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=240) as res:
        return json.load(res)


def main():
    out = Path(sys.argv[1])
    prompts = [f'<|im_start|>user\nWhat is {i} + 21? Reply with only the number.<|im_end|>\n'
               '<|im_start|>assistant\n<think>\n\n</think>\n\n' for i in range(16)]
    refs = [generate(prompt) for prompt in prompts]
    (out/'batch-references.json').write_text(json.dumps({'prompts': prompts, 'responses': refs}))
    for size in (4, 8, 16):
        marker = out/'batch-probe'
        marker.write_text(str(size))
        try:
            rows = generate(prompts[:size])
        finally:
            marker.unlink()
        (out/f'batch-{size}.json').write_text(json.dumps(rows))
        assert len(rows) == size
        hits = sum(r['output_ids'] == ref['output_ids'] and r['text'].strip() == str(i+21)
                   and r['meta_info']['finish_reason']['type'] == 'stop'
                   for i, (r, ref) in enumerate(zip(rows, refs)))
        print(f'client_batch={size} exact_expected_and_c1={hits}', flush=True)


if __name__ == '__main__':
    main()
