import gzip
import hashlib
import json
from pathlib import Path
import random
from transformers import AutoTokenizer

model = Path.home()/'.cache/modelscope/models/Eco-Tech--Qwen4-35B-A3B-w4a8/snapshots/master/tokenizer-compat'
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
rng = random.Random(42)
docs = []
for path in sorted(Path('/usr/share/doc').glob('*/copyright')):
    if path.is_file() and path.stat().st_size < 200_000:
        text = path.read_text(errors='replace')
        if len(text) > 1000:
            docs.append(text)
for path in sorted(Path('/usr/share/man/man1').glob('*.gz')):
    if not path.is_file(): continue
    with gzip.open(path, 'rt', errors='replace') as handle:
        docs.append(handle.read())
assert docs, 'No local text corpus'
rng.shuffle(docs)
corpus = '\n\n'.join(docs)
root = Path('datasets')
root.mkdir(exist_ok=True)
manifest = {}
for size in (1024,2048,4096,8192,16384,32768):
    path = root/f'{size}.jsonl'
    with path.open('w') as stream:
        for sample in range(81):
            start = rng.randrange(len(corpus))
            source = (corpus+corpus)[start:start+size*10]
            source = f'Read the reference material below. Then write a detailed technical explanation of its main ideas and practical implications.\n\nReference {sample+1}\n' + source
            ids = tokenizer.encode(source, add_special_tokens=False)
            assert len(ids) >= size
            for trim in range(2, 65):
                prefix = tokenizer.decode(ids[:size-trim], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                remaining = size - len(tokenizer.encode(prefix, add_special_tokens=False))
                if remaining < 0: continue
                text = prefix + ' reference' * remaining
                if len(tokenizer.encode(text, add_special_tokens=False)) == size: break
            else:
                raise RuntimeError(f'Cannot calibrate {size}/{sample}')
            stream.write(json.dumps({'question':text,'answer':'','max_out_len':1024},ensure_ascii=False)+'\n')
    manifest[str(size)] = {'samples':81,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


for size in manifest:
    path = root/f'{size}.jsonl'
    samples = path.read_bytes().splitlines(keepends=True)
    assert len(samples) == 81
    warm = root/f'{size}-warm.jsonl'
    warm.write_bytes(samples[-1])
    path.write_bytes(b''.join(samples[:-1]))
    manifest[size] = {'samples':80,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'warmup_sha256':hashlib.sha256(warm.read_bytes()).hexdigest()}
(root/'manifest.next').write_text(json.dumps(manifest, indent=2)+'\n')
(root/'manifest.next').replace(root/'manifest.json')
