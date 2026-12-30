"""Freeze deterministic input IDs for the second-round 30-cell matrix."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


CONCURRENCIES = (1, 2, 4, 8, 16)
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
DOMAINS = ('same-domain', 'mixed-domain')
TOPICS = ('volcanic soils', 'radio interferometry', 'municipal water metering', 'literary archives',
          'coastal wetlands', 'restoring pipe organs', 'railway schedules', 'relational cardinality',
          'polynomial interpolation', 'warehouse automation', 'the Silk Road', 'survey weighting',
          'voltage regulation', 'seed preservation', 'thermal radiation', 'accessible buildings')


def hashed(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data, *, indent=None):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, separators=(',', ':') if indent is None else None, indent=indent)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('screen_manifest', type=Path)
    p.add_argument('g1_manifest', type=Path)
    args = p.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    args.output.mkdir()
    cap = max(LENGTHS)
    files = {}
    for domain in DOMAINS:
        rows = {length: [] for length in LENGTHS}
        for seq in range(320):
            topic = 'queueing at municipal libraries' if domain == 'same-domain' else TOPICS[seq % len(TOPICS)]
            note = f'November study V2-{domain}-{seq:03d}: analyze the following collection on {topic}. '
            note += ' '.join(f'Record {i}: examine the historical context, measurement method, conflicting observations, '
                             f'and implications for {topic} using evidence from station {(i*47+seq)%997}. '
                             for i in range(2200))
            body = tokenizer.apply_chat_template([{'role': 'user', 'content': note}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(body, add_special_tokens=False)
            assert len(ids) > cap
            for length in LENGTHS:
                rows[length].append(ids[:length-32] + ids[-32:])
        for length, inputs in rows.items():
            assert len({tuple(row[:128]) for row in inputs}) == len(inputs)
            path = args.output / f'{domain}-{length}.json'
            write(path, inputs)
            files[path.name] = dict(sha256=hashed(path), length=length, count=len(inputs))
    cells = []
    for n in CONCURRENCIES:
        for length in LENGTHS:
            primary = n in (8, 16) and length in (8192, 16384)
            cells.append(dict(concurrency=n, input_tokens=length, output_tokens=1024, primary=primary,
                              requests=max(200, 20*n) if primary else max(30, 5*n)))
    write(args.output / 'manifest.json', dict(files=files, cells=cells, rounds=3,
          order=('AB','BA','AB'), screen_manifest=hashed(args.screen_manifest),
          g1_manifest=hashed(args.g1_manifest), tokenizer=hashed(args.tokenizer / 'tokenizer.json'),
          protocol=dict(temperature=0, seed=42, thinking=False, ignore_eos=True, retries=0)), indent=2)


if __name__ == '__main__':
    main()
